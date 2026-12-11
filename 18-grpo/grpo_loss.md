GRPO损失函数公式：
```math
\begin{align*}
A_i &= \frac{r_i - \mu_g}{\sigma_g + \epsilon} \\
\rho_{i,t} &= \frac{\pi_\theta(y_{i,t}\mid x,y_{i,<t})}{\pi_{\text{old}}(y_{i,t}\mid x,y_{i,<t})} \\
\mathcal L_{\text{GRPO}} &= -\frac1N \sum_i \frac{1}{|o_i|}\sum_t \min\big(\rho_{i,t}A_i,\text{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)A_i\big)
\end{align*}
```