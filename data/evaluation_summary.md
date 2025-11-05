# Model Evaluation Report

**Date:** 2025-11-05T14:26:44.232025

**Iterations:** 1000

**Winner (Conversion):** DQN

**Best Revenue:** DQN

## Comparison Table

| Metric | Random | LinUCB | DQN |
|--------|--------|--------|-----|
| **CTR** | 12.70% | 14.80% | 13.90% |
| **Conversion Rate** | 1.90% | 3.50% | 3.80% |
| **Avg Reward** | 0.0283 | 0.0416 | 0.0549 |
| **Total Revenue** | $202.29 | $241.04 | $421.59 |
| **Total Regret** | 26.60 | 13.25 | 0.00 |

## Detailed Results

### Random

- **Purchases:** 19
- **Views:** 52
- **Clicks:** 56
- **CTR:** 12.70%
- **Conversion Rate:** 1.90%
- **Cumulative Reward:** 28.30
- **Cumulative Revenue:** $202.29
- **Average Reward:** 0.0283
- **Average Revenue:** $0.2023
- **Total Regret:** 26.60

### LinUCB

- **Purchases:** 35
- **Views:** 60
- **Clicks:** 53
- **CTR:** 14.80%
- **Conversion Rate:** 3.50%
- **Cumulative Reward:** 41.65
- **Cumulative Revenue:** $241.04
- **Average Reward:** 0.0416
- **Average Revenue:** $0.2410
- **Total Regret:** 13.25

### DQN

- **Purchases:** 38
- **Views:** 45
- **Clicks:** 56
- **CTR:** 13.90%
- **Conversion Rate:** 3.80%
- **Cumulative Reward:** 54.90
- **Cumulative Revenue:** $421.59
- **Average Reward:** 0.0549
- **Average Revenue:** $0.4216
- **Total Regret:** 0.00

