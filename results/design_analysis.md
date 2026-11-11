# Design analysis

How precisely the planned N400 models can estimate what they are meant to estimate, worked out from the design alone and checked on simulated responses. The recorded N400 is not used anywhere. Every figure is in design_analysis_A.json and design_analysis_B.json; `make design-analysis` produces them and src/n400parts/design_analysis.py explains the method.

## What is assumed

- b_star = 0.0590 microvolts per bit, the size of a surprisal effect: the mean absolute surprisal slope of the 18 fully trained networks of the reproduction, each divided by the SD of its surprisal in bits (range 0.0484 to 0.0675).
- By-participant SD of a slope: 0.0108 microvolts per bit, from the same fits.
- Residual variance 12.34 and the variances of the other random effects: the baseline model of the reproduction (results/af2019_baseline.json).
- The standard errors below take these variances as known. The simulation draws responses from the model and refits it with every variance estimated.
- A negative slope means that more surprisal gives a more negative N400. The information terms of decomposition B reduce surprisal, so under a pure surprisal account their slopes are positive.

## Decomposition A: structural components (model A4)

Components of gpt2 surprisal (decompA_gpt2_components.tsv). 32033 trials, 1487 targets, 24 participants. SD of the predictors over the trials, in bits: S_syntax 0.43, S_semantic 0.53, S_resid 3.06.

| Quantity | Standard error, microvolts per bit | Standard error, in b_star | Smallest effect detectable with 80% power, in b_star |
|---|---|---|---|
| S_syntax | 0.0617 | 1.04 | 2.93 |
| S_semantic | 0.0487 | 0.82 | 2.31 |
| S_resid | 0.0081 | 0.14 | 0.39 |
| syntax_minus_resid | 0.0619 | 1.05 | 2.94 |
| semantic_minus_resid | 0.0493 | 0.84 | 2.34 |

Probability of each category of the decision table under three scenarios, by normal approximation; in brackets the share among 200 simulated data sets. Effects are in units of b_star.

| Scenario | A-i | A-ii | A-iii | A-iv |
|---|---|---|---|---|
| A-1, every part counts like surprisal: S_syntax -1.0, S_semantic -1.0, S_resid -1.0 | 0.90 (0.91) | 0.05 (0.07) | 0.00 (0.00) | 0.05 (0.02) |
| A-2, the structural parts count double: S_syntax -2.0, S_semantic -2.0, S_resid -1.0 | 0.65 (0.66) | 0.35 (0.34) | 0.00 (0.00) | 0.00 (0.00) |
| A-3, only the structural parts count: S_syntax -1.0, S_semantic -1.0, S_resid +0.0 | 0.02 (0.03) | 0.01 (0.01) | 0.34 (0.30) | 0.63 (0.66) |

Simulation against the normal approximation, for the contrasts:

| Scenario | Contrast | Standard error assumed | SD of the simulated estimates | Mean standard error reported by the fits | Share of 95% intervals that contain the truth |
|---|---|---|---|---|---|
| A-1 | syntax_minus_resid | 0.0619 | 0.0631 | 0.0632 | 0.95 |
| A-1 | semantic_minus_resid | 0.0493 | 0.0518 | 0.0506 | 0.96 |
| A-2 | syntax_minus_resid | 0.0619 | 0.0591 | 0.0631 | 0.95 |
| A-2 | semantic_minus_resid | 0.0493 | 0.0479 | 0.0506 | 0.98 |
| A-3 | syntax_minus_resid | 0.0619 | 0.0566 | 0.0634 | 0.95 |
| A-3 | semantic_minus_resid | 0.0493 | 0.0495 | 0.0505 | 0.94 |

Chi-squared of the single surprisal term of models A1 to A3 against the baseline in the simulated data, mean (SD), and the share of data sets in which the chi-squared drops:

| Scenario | A1 | A2 | A3 | A1 - A2 | A1 - A3 | Share A1 > A2 | Share A1 > A3 |
|---|---|---|---|---|---|---|---|
| A-1 | 60.9 (16.3) | 59.9 (16.2) | 58.0 (15.8) | 1.0 (2.1) | 2.9 (3.3) | 0.70 | 0.80 |
| A-2 | 62.8 (15.6) | 60.0 (15.2) | 55.2 (14.6) | 2.9 (2.0) | 7.6 (3.5) | 0.94 | 0.98 |
| A-3 | 1.9 (2.1) | 1.8 (2.0) | 1.7 (1.9) | 0.1 (0.4) | 0.2 (1.0) | 0.56 | 0.58 |

### Model A5: the structural predictors next to surprisal

S_full in bits and the five structural predictors in standard deviations over the targets, each with a by-participant slope; normal approximation only. The unit of comparison is the surprisal effect per standard deviation of S_full, b_star x 4.58 bits = 0.270 microvolts (for S_full itself, b_star).

| Predictor | Standard error, microvolts per SD (per bit for S_full) | Standard error, in surprisal effects | Smallest effect detectable with 80% power, in surprisal effects |
|---|---|---|---|
| S_full | 0.0081 | 0.14 | 0.39 |
| n_dependents | 0.0298 | 0.11 | 0.31 |
| head_distance | 0.0278 | 0.10 | 0.29 |
| depth | 0.0300 | 0.11 | 0.31 |
| closure | 0.0279 | 0.10 | 0.29 |
| semantic_distance | 0.0277 | 0.10 | 0.29 |

## Decomposition B: context parts

Scores of gpt2 with 300 bag and 500 control draws per target. 32033 trials, 1487 targets, 24 participants. SD of the predictors over the trials, in bits: S_ctrl 3.51, I_bag 2.20, I_order 1.76, I_format 0.75.

| Quantity | Standard error, microvolts per bit | Standard error, in b_star | Smallest effect detectable with 80% power, in b_star |
|---|---|---|---|
| S_ctrl | 0.0275 | 0.47 | 1.31 |
| I_bag | 0.0115 | 0.20 | 0.55 |
| I_order | 0.0163 | 0.28 | 0.78 |
| I_format | 0.0313 | 0.53 | 1.49 |
| Delta | 0.0218 | 0.37 | 1.03 |

Probability of each category of the decision table under three scenarios, by normal approximation; in brackets the share among 200 simulated data sets. Effects are in units of b_star.

| Scenario | B-A | B-B | B-C | B-D | B-E | other |
|---|---|---|---|---|---|---|
| B-1, every part counts like surprisal: S_ctrl -1.0, I_bag +1.0, I_order +1.0, I_format +1.0 | 0.92 (0.93) | 0.02 (0.02) | 0.01 (0.00) | 0.03 (0.03) | 0.03 (0.03) | 0.00 (0.00) |
| B-2, order information counts half: S_ctrl -1.0, I_bag +1.0, I_order +0.5, I_format +1.0 | 0.43 (0.38) | 0.26 (0.31) | 0.01 (0.01) | 0.00 (0.01) | 0.30 (0.29) | 0.00 (0.00) |
| B-3, order information does not count: S_ctrl -1.0, I_bag +1.0, I_order +0.0, I_format +1.0 | 0.02 (0.05) | 0.75 (0.76) | 0.00 (0.00) | 0.00 (0.00) | 0.20 (0.17) | 0.03 (0.01) |

Simulation against the normal approximation, for the contrasts:

| Scenario | Contrast | Standard error assumed | SD of the simulated estimates | Mean standard error reported by the fits | Share of 95% intervals that contain the truth |
|---|---|---|---|---|---|
| B-1 | Delta | 0.0218 | 0.0207 | 0.0221 | 0.95 |
| B-2 | Delta | 0.0218 | 0.0232 | 0.0221 | 0.93 |
| B-3 | Delta | 0.0218 | 0.0227 | 0.0220 | 0.94 |
