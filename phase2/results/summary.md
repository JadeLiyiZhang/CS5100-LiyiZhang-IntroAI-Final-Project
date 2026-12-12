# Phase 2 results

dF1 / dAUC = model minus baseline on the same split; wins = splits where the model is higher.

## Experiment 1: Feature selection, round 1 (k chosen from [5, 10, 20], 10 splits)

| Model | F1 mean | F1 std | ROC AUC mean | ROC AUC std |
|---|---|---|---|---|
| Gradient Boosting, all features | 0.5106 | 0.0393 | 0.6282 | 0.0377 |
| Gradient Boosting, reduced features | 0.4801 | 0.0485 | 0.6067 | 0.0548 |

| Comparison | Mean dF1 | F1 wins | Mean dAUC | AUC wins |
|---|---|---|---|---|
| Gradient Boosting, reduced features - Gradient Boosting, all features | -0.0306 | 1/10 | -0.0215 | 2/10 |

## Experiment 1: Feature selection, round 2 (k chosen from [5, 10, 20, 30, 40], 10 splits)

| Model | F1 mean | F1 std | ROC AUC mean | ROC AUC std |
|---|---|---|---|---|
| Gradient Boosting, all features | 0.5106 | 0.0393 | 0.6282 | 0.0377 |
| Gradient Boosting, reduced features | 0.4917 | 0.0496 | 0.6350 | 0.0607 |

| Comparison | Mean dF1 | F1 wins | Mean dAUC | AUC wins |
|---|---|---|---|---|
| Gradient Boosting, reduced features - Gradient Boosting, all features | -0.0190 | 4/10 | +0.0068 | 4/10 |

## Experiment 2: Stacking (10 splits)

| Model | F1 mean | F1 std | ROC AUC mean | ROC AUC std |
|---|---|---|---|---|
| Scratch Random Forest | 0.5190 | 0.0418 | 0.6247 | 0.0733 |
| Gradient Boosting | 0.5106 | 0.0393 | 0.6282 | 0.0377 |
| Logistic Regression | 0.5353 | 0.0187 | 0.6487 | 0.0297 |
| Stacking | 0.5296 | 0.0273 | 0.6560 | 0.0433 |

| Comparison | Mean dF1 | F1 wins | Mean dAUC | AUC wins |
|---|---|---|---|---|
| Stacking - Scratch Random Forest | +0.0106 | 7/10 | +0.0313 | 6/10 |
| Stacking - Gradient Boosting | +0.0189 | 8/10 | +0.0277 | 9/10 |
| Stacking - Logistic Regression | -0.0057 | 4/10 | +0.0073 | 6/10 |

## Experiment 3: Online learning (20 splits)

| Model | F1 mean | F1 std | ROC AUC mean | ROC AUC std |
|---|---|---|---|---|
| Fixed experts, equal weights | 0.5131 | 0.0199 | 0.6488 | 0.0265 |
| Fixed experts, adaptive score weights | 0.5162 | 0.0195 | 0.6481 | 0.0266 |
| Retrained experts, equal weights | 0.5199 | 0.0175 | 0.6635 | 0.0195 |
| Retrained experts, adaptive score weights | 0.5166 | 0.0188 | 0.6629 | 0.0196 |

| Comparison | Mean dF1 | F1 wins | Mean dAUC | AUC wins |
|---|---|---|---|---|
| Fixed experts, adaptive score weights - Fixed experts, equal weights | +0.0032 | 11/20 | -0.0007 | 9/20 |
| Retrained experts, adaptive score weights - Retrained experts, equal weights | -0.0033 | 7/20 | -0.0006 | 10/20 |
| Retrained experts, equal weights - Fixed experts, equal weights | +0.0068 | 12/20 | +0.0146 | 12/20 |
