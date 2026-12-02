<!-- page 1 (sample_page.png) -->

Annualized Volatility & Sharpe Ratio
σann = √252 · √ (1 N -1 ∑ N (r t - r ) 2
SR = E[R p - R f ] σp
Definitions:
1. r_t denotes the daily simple return on trading day t, and r_bar is the sample mean return.
2. 252 represents the standard number of trading days per calendar year.
3. R_p and R_f denote portfolio return and risk-free rate, respectively.
Notes:
Annualized volatility scales daily dispersion by sqrt(252) under i.i.d. daily returns, while the Sharpe Ratio measures excess return per unit of total portfolio volatility.

### Formulas

$$\sigma_{\mathsf{ann}}=\sqrt{252}\cdot\sqrt{\frac{1}{N-1}\sum_{t=1}^{N}(r_{t}-\bar{r})^{2}}$$

$$\mathsf{S R}=\frac{E[R_{p}-R_{f}]}{\sigma_{p}}$$
