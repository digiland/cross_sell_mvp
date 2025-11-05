# Feature Engineering Report
## Subscriber Features
- Total subscribers: 99574
- Features per subscriber: 9
- RFM Scores: [1-5] scale
  - Recency: Lower is better (1-5)
  - Frequency: Higher is better (1-5)
  - Monetary: Higher is better (1-5)
- Categorical: subscriber_type, preferred_currency
- Normalized features: StandardScaler

## Product Features
- Total products: 84
- Features per product: 13
- Categories: DATA_BUNDLE, VOICE_BUNDLE, SMS
- Validity periods: DAILY, WEEKLY, MONTHLY
- Price tiers: 1-3 scale
- Normalized features: StandardScaler

## Feature Statistics
- Subscriber features:
  - serviceclass: mean=0.000, std=1.000
  - avg_recharge_amount: mean=0.000, std=1.000
  - rfm_score: mean=0.000, std=0.000
  - recency_score: mean=0.000, std=0.000
  - frequency_score: mean=1.000, std=0.000
  - monetary_score: mean=2.103, std=1.207
  - is_prepaid: mean=0.891, std=0.312
  - is_postpaid: mean=0.109, std=0.312
  - is_usd_preferred: mean=0.114, std=0.317
