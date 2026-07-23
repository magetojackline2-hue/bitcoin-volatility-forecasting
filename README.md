# Bitcoin Price Volatility Forecasting — GARCH vs. LSTM vs. Hybrid Models

A deep learning / time-series project comparing statistical (GARCH family) and neural network (LSTM) approaches to forecasting Bitcoin's daily volatility, plus a hybrid model combining both — validated against the S&P 500 for generalizability.

Group project — MSc AI & Data Science for Digital Business Management, Hochschule Furtwangen University (HFU).

## Motivation

Bitcoin exhibits extreme volatility compared to traditional assets — heavy-tailed return distributions and pronounced volatility clustering (periods of high volatility persist and group together). Accurate volatility forecasts support risk assessment (Value-at-Risk) and informed decision-making for investors navigating crypto markets.

## Objective

Forecast Bitcoin's daily volatility using three complementary approaches:
1. **GARCH family models** (statistical) — GARCH(1,1), EGARCH, GJR-GARCH
2. **LSTM neural network** (deep learning)
3. **Hybrid models** combining both methodologies

Then test generalizability by repeating the full pipeline on the **S&P 500** (^GSPC).

## Data & Methodology

- Daily BTC-USD prices converted to log returns for stationarity
- Sequential train / validation / test split for unbiased evaluation
- 11 LSTM input features: 5 lagged returns, 5 lagged realized volatility values, and a 21-day rolling mean absolute return

![BTC Price History and Log Returns](screenshots/01_btc_price_history.jpg)

## GARCH Family Models

| Model | Captures |
|---|---|
| GARCH(1,1) | Standard volatility clustering — variance as a function of past shocks and variance |
| EGARCH | Asymmetric volatility — negative shocks impact volatility more than positive ones of the same size |
| GJR-GARCH | Leverage effect — bad news increases volatility more than good news of equal magnitude, via a threshold term |

Asymmetric models (EGARCH, GJR-GARCH) matter more in crypto because these markets react more strongly to bad news and panic events than to equally-sized positive moves.

![GARCH vs EGARCH vs GJR-GARCH](screenshots/02_garch_egarch_gjr_comparison.jpg)

**Best GARCH variant: EGARCH** (lowest RMSE/MAE across candidates)

## LSTM Model

`LSTM(64 units)` with 11 input features (~19,456 parameters — a reasonable ratio for ~2,800 training samples, following the ~10-samples-per-parameter rule of thumb). Trained with early stopping (patience=15) monitoring validation loss.

## LSTM vs. GARCH — Bitcoin Results

![LSTM vs GARCH Predictions](screenshots/03_lstm_vs_garch_predictions.jpg)

| Metric | GARCH (EGARCH) | LSTM | Improvement |
|---|---|---|---|
| RMSE | 0.429 | 0.089 | **79.2%** |
| MAE | 0.378 | 0.062 | **83.6%** |
| R² | −3.28 | 0.812 | **124.8%** |

LSTM substantially outperformed GARCH on Bitcoin — GARCH's negative R² indicates it performed worse than simply predicting the mean, while LSTM explained ~81% of variance in realized volatility.

## Hybrid Models

Three hybrid strategies were tested:
1. **Feature-Enhanced** — GARCH conditional volatility added as an LSTM input feature
2. **Residual-Based** — LSTM predicts the residual (error) of the GARCH forecast; final forecast = GARCH + LSTM correction
3. **Ensemble** — simple average of GARCH and LSTM predictions

| Model | RMSE | MAE | R² |
|---|---|---|---|
| GARCH | 0.429 | 0.378 | −3.28 |
| LSTM | 0.089 | 0.062 | 0.812 |
| Hybrid (Feature-Enhanced) | 0.125 | 0.088 | 0.632 |
| Hybrid (Residual-Based) | 0.091 | 0.063 | 0.803 |
| Hybrid (Ensemble) | 0.225 | 0.186 | −0.195 |

## Cross-Asset Validation: S&P 500

To test whether the pattern held beyond crypto, the same pipeline was run on the S&P 500.

| Metric | GARCH (EGARCH) | LSTM |
|---|---|---|
| RMSE | 0.160 | 0.042 |
| R² | −1.275 | 0.849 |

LSTM won on both assets. GARCH consistently struggled with the noise and regime changes in both markets, while LSTM adapted to nonlinear patterns more effectively. On the S&P 500, hybrid approaches only matched — not meaningfully beat — the standalone LSTM.

![Final Model Comparison](screenshots/04_final_model_comparison.jpg)
![Performance Metrics Across Models](screenshots/05_performance_metrics.jpg)

## Key Takeaways

- **LSTM is the clear winner on both assets** — it learns complex, nonlinear volatility patterns that GARCH's linear structure cannot capture
- **GARCH fails in noisy, regime-shifting markets** — evidenced by negative R² on both BTC and S&P 500
- **Hybrid complexity isn't always worth it** — on the S&P 500, hybrid gains over pure LSTM were negligible; on BTC, the residual-based hybrid came close to LSTM but didn't beat it
- **Asymmetric GARCH variants (EGARCH) matter for crypto** — negative shocks drive disproportionately large volatility increases, consistent with panic-driven crypto market behavior

## Future Work

- Incorporate additional predictors (trading volume, macroeconomic indicators, sentiment data)
- Generalize further across asset classes to test robustness

## Repo Structure

```
bitcoin-volatility-forecasting/
├── README.md
└── screenshots/
    ├── 01_btc_price_history.jpg
    ├── 02_garch_egarch_gjr_comparison.jpg
    ├── 03_lstm_vs_garch_predictions.jpg
    ├── 04_final_model_comparison.jpg
    └── 05_performance_metrics.jpg
```

## Team

Group of 4 — MSc AI & Data Science for Digital Business Management, HFU Furtwangen

---

**Author:** Jacqueline Mageto
[LinkedIn](https://linkedin.com/in/jacqueline-mageto)
