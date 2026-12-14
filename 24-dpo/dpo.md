# DPO：原理与实现

## 简要解释

RLHF 需要先训 reward model，再用 PPO 在线优化，同时驻留 policy / reference / reward / value 四个模型，代价高且难调。

DPO 指出：带 KL 约束的奖励最大化问题有闭式最优解，因此可以把奖励反解成策略自身的函数（隐式奖励），直接代入 Bradley–Terry 偏好模型，得到一个在偏好对 `(x, y_w, y_l)` 上的离线二分类损失。于是 reward model 被消掉，偏好对齐退化为一次监督训练：**1 个可训练策略 + 1 个冻结 reference**。

## DPO 公式推导

**① 对齐目标**：最大化奖励，同时用 KL 约束策略不偏离 reference，$\beta$ 控制约束强度。

$$
\max_{\pi_\theta}\ \mathbb{E}\big[r(x,y)\big]-\beta\,\mathrm{KL}\big(\pi_\theta(\cdot|x)\,\|\,\pi_{\text{ref}}(\cdot|x)\big)
$$

**② 闭式最优解**：

$$
\pi^*(y|x)=\frac{1}{Z(x)}\pi_{\text{ref}}(y|x)\exp\!\Big(\frac{r(x,y)}{\beta}\Big),\qquad
Z(x)=\sum_{y}\pi_{\text{ref}}(y|x)\exp\!\Big(\frac{r(x,y)}{\beta}\Big)
$$

$Z(x)$ 只依赖 prompt，与具体回答 $y$ 无关。

**③ 反解奖励**：

$$
r(x,y)=\beta\log\frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)}+\beta\log Z(x)
$$

**④ 代入 Bradley–Terry 并取负对数**：$P(y_w\succ y_l)=\sigma(r_w-r_l)$，$\beta\log Z(x)$ 在相减时抵消。

$$
\mathcal{L}_{\text{DPO}}=-\mathbb{E}\log\sigma\!\left(\beta\log\frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)}-\beta\log\frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)
$$

记 $\text{margin}=\beta\big[(\log\pi_\theta(y_w)-\log\pi_{\text{ref}}(y_w))-(\log\pi_\theta(y_l)-\log\pi_{\text{ref}}(y_l))\big]$，则 $\mathcal{L}=-\log\sigma(\text{margin})$。

**梯度**：

$$
\nabla_\theta\mathcal{L}=-\beta\,\sigma(-\text{margin})\Big[\nabla_\theta\log\pi_\theta(y_w|x)-\nabla_\theta\log\pi_\theta(y_l|x)\Big]
$$

方向是抬高 chosen、压低 rejected；$\sigma(-\text{margin})$ 自动降低已分对样本的权重。
