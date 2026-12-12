# PPO 损失公式

## 总损失

```math
\begin{aligned}
L(\theta)=\,&-\frac{1}{B}\sum_{t=1}^{B}\min\Big(r_t(\theta)\hat{A}_t,\ \operatorname{clip}\big(r_t(\theta),\,1-\epsilon,\,1+\epsilon\big)\hat{A}_t\Big)\\
&+\frac{c_1}{B}\sum_{t=1}^{B}\frac{1}{2}\big(V_\theta(s_t)-\hat{R}_t\big)^{2}\\
&-\frac{c_2}{B}\sum_{t=1}^{B}\mathcal{S}\big[\pi_\theta\big](\cdot\mid s_t)
\end{aligned}
```

```math
\begin{aligned}
\epsilon&=0.2 &&(\texttt{clip})\\
c_1&=0.5 &&(\texttt{vf\_coef})\\
c_2&=0.01 &&(\texttt{ent\_coef})\\
B&=4\ \text{(本例)} &&(\texttt{B})
\end{aligned}
```

三行分别是：策略项（clip 目标）、价值项（回归回报）、熵项（鼓励探索）。第一、三项前是负号，因为最小化 `L` 等于最大化策略收益与熵；第二项是正号，因为要让价值预测逼近目标。

## 策略项：概率比与截断

```math
r_t(\theta)=\exp\Big(\log\pi_\theta(a_t\mid s_t)-\log\pi_{\theta_{\text{old}}}(a_t\mid s_t)\Big)
=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\text{old}}}(a_t\mid s_t)}
```

```math
\min\big(r\hat{A},\ \operatorname{clip}(r)\hat{A}\big)=
\begin{cases}
(1+\epsilon)\hat{A}, & \hat{A}>0\ \text{且}\ r>1+\epsilon & \text{越界，梯度为 } 0,\ \text{不再加大概率}\\
(1-\epsilon)\hat{A}, & \hat{A}<0\ \text{且}\ r<1-\epsilon & \text{越界，梯度为 } 0,\ \text{不再压低概率}\\
r\hat{A}, & \text{其余} & \text{未越界，正常给梯度}
\end{cases}
```


## 价值项：为什么多一个 1/2

```math
\frac{\partial}{\partial V_\theta}\left[\frac{1}{2}\big(V_\theta-\hat{R}\big)^{2}\right]=V_\theta-\hat{R}
```

乘 1/2 后梯度恰好等于误差本身，与策略项的量级（优势 `Â`）一致

