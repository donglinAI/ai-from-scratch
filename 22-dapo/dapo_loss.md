```math
\begin{align*}
A_i &= \frac{r_i - \mu_g}{\sigma_g + \epsilon} \\
\rho_{i,t} &= \frac{\pi_\theta(y_{i,t}\mid x,y_{i,<t})}{\pi_{\text{old}}(y_{i,t}\mid x,y_{i,<t})} \\
\mathcal L_{\text{DAPO}} &= -\frac{1}{\text{total tokens}} \sum_{i,t} \min\big(\rho_{i,t}A_i,\text{clip}(\rho_{i,t},1-\varepsilon_{\text{low}},1+\varepsilon_{\text{high}})A_i\big)
\end{align*}
```