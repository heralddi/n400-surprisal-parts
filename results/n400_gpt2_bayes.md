# Bayesian model of decomposition B: gpt2

The model of decomposition B with priors on every parameter (src/n400parts/bayes.py), sampled with 4 chains of 2000 draws. Slopes in microvolts per bit; intervals are 95% equal-tailed posterior intervals.

Category: **B-A**. One number is enough: the slope of I_order is reliably positive and the interval of Delta contains zero.

Divergent transitions: 0; largest R-hat 1.005 (SD (0+log_freq|subj_nr)); smallest effective sample size 915 ((Intercept)), over every fixed effect, the residual SD and every random-effect SD.

The fit meets the convergence criteria (no divergent transitions, R-hat at most 1.01, effective sample size at least 400) after 2 runs.

| Quantity | Posterior mean | Posterior SD | 95% interval | R-hat | Effective sample size |
|---|---|---|---|---|---|
| S_ctrl | -0.0651 | 0.0290 | [-0.1221, -0.0080] | 1.000 | 6914 |
| I_bag | +0.0255 | 0.0138 | [-0.0012, +0.0526] | 1.000 | 8444 |
| I_order | +0.0743 | 0.0194 | [+0.0359, +0.1122] | 1.000 | 7884 |
| I_format | -0.0221 | 0.0306 | [-0.0814, +0.0384] | 1.000 | 10876 |
| closed | -0.0447 | 0.0826 | [-0.2083, +0.1144] | 1.000 | 10883 |
| Delta = I_order - I_bag | +0.0488 | 0.0251 | [-0.0018, +0.0976] | 1.000 | 7881 |

Maximum likelihood (results of scripts/fit_n400.py): category B-D, Delta +0.0488 [+0.0009, +0.0967]. The two analyses differ; the more conservative category is B-A.
