# Baseline Analysis Report
Generated: 2025-11-05T12:45:21.320296

## Executive Summary

- **Total Subscribers:** 99,574
- **Product Catalog:** 84 SKUs
- **Avg Spend per Subscriber:** 451.45 ZWG
- **Avg Recharges:** 1.0 per subscriber
- **Baseline Engagement Rate:** 0.00%

## Subscriber Type Distribution

### Prepaid
- Count: 88,709
- Avg Spend: 26.81 ZWG
- Avg Frequency: 1.0 transactions
- Avg Recency: 35 days

### Postpaid
- Count: 10,843
- Avg Spend: 3926.43 ZWG
- Avg Frequency: 1.0 transactions
- Avg Recency: 35 days

### Staff
- Count: 15
- Avg Spend: 7.64 ZWG
- Avg Frequency: 1.0 transactions
- Avg Recency: 35 days

### Hybrid
- Count: 7
- Avg Spend: 0.00 ZWG
- Avg Frequency: 1.0 transactions
- Avg Recency: 35 days

## Customer Segments (RFM Analysis)

### At Risk
- Size: 0 (0.0%)
- Avg Monetary Value: nan ZWG
- Avg Frequency: nan transactions
- Avg Recency: nan days

### Potential
- Size: 0 (0.0%)
- Avg Monetary Value: nan ZWG
- Avg Frequency: nan transactions
- Avg Recency: nan days

### Loyal
- Size: 0 (0.0%)
- Avg Monetary Value: nan ZWG
- Avg Frequency: nan transactions
- Avg Recency: nan days

### VIP
- Size: 0 (0.0%)
- Avg Monetary Value: nan ZWG
- Avg Frequency: nan transactions
- Avg Recency: nan days

## Product Catalog Analysis

### DATA_BUNDLE
- Total Products: 67
- Avg Price: $16.66
- Top Products:
  - ZWG 0.80 = Peak 4MB + O/Peak 1MB WhatsApp
  - ZWG 40.32 =Peak 240MB + O/Peak 5MB WhatsApp
  - ZWG 4 = Peak 20MB + O/Peak 5MB Facebook

### SMS
- Total Products: 6
- Avg Price: $1.18
- Top Products:
  - $0.15 = Peak 50 O/Peak 20
  - $0.35 = Peak 100 O/Peak 30
  - $0.75 = Peak 214 O/Peak 26

### VOICE_BUNDLE
- Total Products: 11
- Avg Price: $6.67
- Top Products:
  - $0.50 = BOJ 30mins -24 Peak, 6 O/Peak
  - $3.50 = BOJ 250mins -140 On-Net, 28 Off Net, 82 O/Peak
  - $6.50 = BOJ 500mins -271 On-Net, 40 Off-Net 189 O/Peak

## Key Insights & Recommendations

1. **Cold Start Problem:** No historical purchase data available
   - Recommendation: Use content-based filtering initially (product features)
   - Use LinUCB to learn from first interactions

2. **Prepaid Dominance:** 89% prepaid vs 11% postpaid
   - Tailor recommendations by subscriber type
   - Different pricing sensitivity for each segment

3. **Price Sensitivity:** Highly variable spend patterns
   - Segment by monetary value for targeting
   - Consider currency preference (USD vs ZWG)

4. **Product Mix:** Data bundles dominate (80%)
   - Cross-sell opportunity: Voice + Data combinations
   - Upsell: Bundle packages with higher validity periods

