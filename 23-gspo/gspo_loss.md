GSPO 损失函数公式:

```math
\begin{align*}
\hat A_i &= \frac{r_i - \mu_g}{\sigma_g + \epsilon} \\
s_i &= \exp\left(\frac{1}{|o_i|}\sum_{t}\log\frac{\pi_\theta(y_{i,t}\mid x,y_{i,<t})}{\pi_{\text{old}}(y_{i,t}\mid x,y_{i,<t})}\right) \\
\mathcal L_{\text{GSPO-token}} &= -\frac1N \sum_i \frac{1}{|o_i|}\sum_t \min\big(s_i \hat A_i,\text{clip}(s_i,1-\varepsilon,1+\varepsilon)\hat A_i\big)
\end{align*}
```