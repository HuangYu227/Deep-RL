- DQN 即 Deep Q Network

#### 一些前置概念
- 折扣回报
$$U_t=R_t +\gamma*R_{t+1}+... +\gamma^{n-t}*R_n $$
	折扣回报是一个随机量，随机性来自t时刻之后的所有状态动作
- 动作价值函数 是对折扣回报的期望
$$Q_{\pi}(s_t,a_t)=\mathbb{E}\left[U_t\mid S_t=s_t,A_t = a_t \right] $$
- 动作价值函数的期望消除了时间t之后所有状态动作

- 最优动作价值函数 是动作价值函数的最大值，不管未来采取什么策略
$$Q_*(s_t,a_t) = max_{\pi}Q_{\pi}(s_t,a_t) $$

**Questions**:
- 1.我们为什么要引入最优动作价值函数？
- 2.我们怎么拿到这个最优动作价值函数？
- 3.DQN需要注意？

**Answers**：
- 1.最优动作价值函数可以给我们提供下一个动作的最优值，从而拿到最大的奖励，就像能预测未来一样
- 2.可以用深度Q网络去拟合这个函数：首先随机初始化参数$\omega$，然后去学习$\omega$，输入状态s，输出的Q值是一个n* 1维向量，表示每一个动作的评分
- 3.使用DQN必须确保动作数是有限的

**区分**：TD算法是一种思想，Q-learning和DQN都采用了这种思想，其中Q表格法适用于状态动作均有限，DQN不适用动作数无限的情况
## DQN
#### DQN的梯度
$$\nabla_{\omega} Q(s,a;\omega)\triangleq \frac{\partial Q(s,a;\omega)}{\partial \omega} $$
- 分子的$Q(s,a;\omega)$是一个标量，因此得到的梯度维度和参数$\omega$完全相同

#### TD算法
- 我们先简化问题，考虑一个驾车时间预测模型，假如说从成都到浙江我驾车10h，这个作为预测值$\hat{q}$，之后我实际上驾车9h，这个就是真实值$\hat{y}$，那么为了让我们的预测模型更准，我们用梯度下降去更新参数
首先定义损失函数，用的是MSE$$L(\omega)=\frac{1}{2}\left[Q(s,d;\omega)-\hat{y} \right]^2 $$
计算梯度$$\nabla L(\omega) = (\hat{q}-\hat{y})*\nabla Q(s,d,\omega) $$
更新梯度$$\omega=\omega-\alpha \nabla L(\omega)$$
通过以上训练能让我们的预测模型更精准


- 现在回到我们的DQN，我们引入TD算法：在驾车的过程中假如中间通过一段已知时间的距离，比如从成都到绵阳驾车3h，然后我可以再预测从绵羊到浙江的时间假如是8h。其中的3h是真实数据，10h和11h是模型预测的估计值，但是相比于纯估计10h后者更接近真实情况（有一部分的事实）
通过这个例子，我们定义如下参数：

预测值：$$\hat{q} $$
TD target:$$\hat{y}\triangleq r+\hat{q'} $$
TD error:$$\delta=\hat{q} -\hat{y} $$
损失函数:$$L(\omega)=\frac{1}{2}\left[\hat{q}-\hat{y} \right]^2 $$
梯度:$$\nabla L(\omega) = (\hat{q}-\hat{y})*\delta*\nabla Q(s,d,\omega) $$
	这里有个细节$\hat{y}$其实也是$\omega$的函数，这里我们没有对它求偏导，把它视作常数。我的理解是因为$\hat{y}$的Q网络作为目标网络其实是延迟更新

#### 用TD训练DQN
$$G_{t} \triangleq \sum_{k=0}^{\infty} \gamma^{k} R_{t+k+1}
0 \leq \gamma < 1  \tag1 $$
$$q_*(s, a) \stackrel{\triangle}{=} \max_{\pi} q_{\pi}(s, a) = \max_{\pi} \mathbb{E}_{\pi} \left[ \sum_{k=0}^{\infty} \gamma^k R_{t+k+1} \middle| S_t = s, A_t = a \right] \tag2 $$
通过折扣回报和最优动作价值函数我们可以推得最优贝尔曼方程$$
Q^*(s,a)
= \mathbb{E}_{\,S_{t+1}\sim P(\cdot\mid s,a)}\!\left[
r(s,a,S_{t+1}) + \gamma \max_{a'} Q^*(S_{t+1},a')
\middle| S_t = s, A_t = a
\right] \tag 3
$$
发现最优贝尔曼方程右边式子是一个期望，可以用蒙特卡洛来近似这个期望
$$Q_*(s_t,a_t)≈r_t + \gamma \max_{a'} Q^*(s_{t+1},a') $$
我们观测到的四元组是：$$(s_t,a_t,r_t,s_{t+1}) $$
	这个抽样与控制智能体的策略无关，所以可以把数据收集和更新参数分开

**训练流程**
$(s_t,a_t,r_t,s_{t+1})$通过行为策略采样得到，常用的行为策略有$\epsilon-greedy$贪心策略
一个回合的这种四元组可以存入缓存，称为**经验回放缓存**

给定一个$(s_t,a_t,r_t,s_{t+1})$，我们计算出预测值
$$\hat{q_t}=Q(s_t,a_t;\omega) $$
和TD目标、TD误差$$\hat{y_t}= r_t+\gamma \max_{a} Q^*(s_{t+1},a) $$
	注意这里的a是下一个状态的任意a
$$\delta_t=\hat{q_t}-\hat{y_t} $$
更新参数:$$\omega_{new}=\omega_{old}-\alpha \delta\nabla Q(\omega)$$

## Q学习算法
更新
$$\hat{y_t}=r_t+\gamma ·\max_{a_t}Q(s_{t+1},a_t) $$$$Q(s_t,a_t)\leftarrow (1-\alpha)Q(s_t,a_t)+\alpha ·\hat{y_t} $$

## 同策略与异策略
行为策略：控制智能体与环境交互收集经验的策略
目标策略：用来控制智能体的策略

DQN的目标策略是确定性策略:$a_t=argmax_aQ(s_t,a;\omega)$，行为策略是$\epsilon-greedy$贪心策略

行为策略和目标策略相同则是同策略，反之则是异策略




