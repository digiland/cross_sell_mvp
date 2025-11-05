"""
Feature Engineering Pipeline for Cross-Sell/Upsell Recommendation System
Handles RFM calculation, categorical encoding, and feature normalization
"""

import sqlite3
import numpy as np
import pandas as pd
import pickle
import logging
from pathlib import Path
from typing import Tuple, Dict, List
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Feature engineering pipeline for subscribers and products"""

    def __init__(self, db_path: str = 'data/recommender.db', output_dir: str = 'data'):
        self.db_path = db_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        self.subscriber_scaler = None
        self.product_scaler = None
        self.feature_names = None

    def connect_db(self):
        """Connect to database"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def build_subscriber_features(self) -> pd.DataFrame:
        """
        Build feature matrix for subscribers
        Returns: DataFrame with subscriber_id and features
        """
        logger.info("Building subscriber features...")

        conn = self.connect_db()
        
        # Load subscriber data
        query = '''
            SELECT 
                subscriber_id,
                subscriber_type,
                serviceclass,
                total_recharges,
                avg_recharge_amount,
                recency_days,
                frequency_count,
                monetary_value,
                preferred_currency
            FROM subscribers
        '''
        
        df = pd.read_sql_query(query, conn)
        conn.close()

        logger.info(f"Loaded {len(df)} subscribers")

        # Calculate RFM scores (1-5 scale)
        df['recency_score'] = pd.qcut(df['recency_days'], q=5, labels=False, duplicates='drop')
        df['recency_score'] = 5 - df['recency_score']  # Invert: lower recency is better
        
        df['frequency_score'] = pd.qcut(df['frequency_count'], q=5, labels=False, duplicates='drop')
        df['frequency_score'] = df['frequency_score'] + 1  # Scale to 1-5
        
        df['monetary_score'] = pd.qcut(df['monetary_value'], q=5, labels=False, duplicates='drop')
        df['monetary_score'] = df['monetary_score'] + 1  # Scale to 1-5

        # Ensure numeric
        df['recency_score'] = df['recency_score'].astype(float)
        df['frequency_score'] = df['frequency_score'].astype(float)
        df['monetary_score'] = df['monetary_score'].astype(float)

        # Calculate RFM composite score
        df['rfm_score'] = (df['recency_score'] + df['frequency_score'] + df['monetary_score']) / 3

        # Categorical features: one-hot encode
        df['is_prepaid'] = (df['subscriber_type'] == 'Prepaid').astype(int)
        df['is_postpaid'] = (df['subscriber_type'] == 'Postpaid').astype(int)
        df['is_usd_preferred'] = (df['preferred_currency'] == 'USD').astype(int)

        # Normalize numerical features
        numerical_features = ['serviceclass', 'avg_recharge_amount', 'rfm_score']
        df_normalized = df.copy()

        self.subscriber_scaler = StandardScaler()
        df_normalized[numerical_features] = self.subscriber_scaler.fit_transform(df[numerical_features])

        # Select final features
        feature_cols = [
            'subscriber_id',
            'serviceclass', 'avg_recharge_amount', 'rfm_score',
            'recency_score', 'frequency_score', 'monetary_score',
            'is_prepaid', 'is_postpaid', 'is_usd_preferred'
        ]

        result = df_normalized[feature_cols].copy()
        result = result.fillna(0)

        logger.info(f"✓ Generated {len(feature_cols) - 1} subscriber features")
        self._print_feature_stats(result, 'Subscriber Features')

        return result

    def build_product_features(self) -> pd.DataFrame:
        """
        Build feature matrix for products
        Returns: DataFrame with product_id and features
        """
        logger.info("Building product features...")

        conn = self.connect_db()

        query = '''
            SELECT 
                product_id,
                code,
                name,
                category,
                type,
                validity_period,
                price_usd,
                price_zwg,
                quantity,
                unit_type,
                active
            FROM products
        '''

        df = pd.read_sql_query(query, conn)
        conn.close()

        logger.info(f"Loaded {len(df)} products")

        # Categorical one-hot encoding
        df['is_data_bundle'] = (df['category'] == 'DATA_BUNDLE').astype(int)
        df['is_voice_bundle'] = (df['category'] == 'VOICE_BUNDLE').astype(int)
        df['is_sms_bundle'] = (df['category'] == 'SMS').astype(int)

        df['is_daily'] = (df['validity_period'] == 'DAILY').astype(int)
        df['is_weekly'] = (df['validity_period'] == 'WEEKLY').astype(int)
        df['is_monthly'] = (df['validity_period'] == 'MONTHLY').astype(int)

        # Price features
        df['has_usd_price'] = (df['price_usd'].notna()).astype(int)
        df['has_zwg_price'] = (df['price_zwg'].notna()).astype(int)

        # Fill missing prices with median
        df['price_usd'] = df['price_usd'].fillna(df['price_usd'].median())
        df['price_zwg'] = df['price_zwg'].fillna(df['price_zwg'].median())

        # Calculate price tier (1-3 scale)
        df['price_tier'] = pd.qcut(df['price_usd'], q=3, labels=False, duplicates='drop')
        df['price_tier'] = df['price_tier'] + 1  # Scale to 1-3

        # Normalize numerical features
        numerical_features = ['price_usd', 'price_zwg', 'quantity', 'price_tier']
        df_normalized = df.copy()

        self.product_scaler = StandardScaler()
        df_normalized[numerical_features] = self.product_scaler.fit_transform(df[numerical_features])

        # Select final features
        feature_cols = [
            'product_id',
            'price_usd', 'price_zwg', 'quantity', 'price_tier',
            'is_data_bundle', 'is_voice_bundle', 'is_sms_bundle',
            'is_daily', 'is_weekly', 'is_monthly',
            'has_usd_price', 'has_zwg_price', 'active'
        ]

        result = df_normalized[feature_cols].copy()
        result = result.fillna(0)

        logger.info(f"✓ Generated {len(feature_cols) - 1} product features")
        self._print_feature_stats(result, 'Product Features')

        return result

    def build_context_matrix(self) -> Tuple[pd.DataFrame, List[str]]:
        """
        Build combined context features for LinUCB
        Combines subscriber + product features for recommendation context
        """
        logger.info("Building context matrix...")

        subscriber_features = self.build_subscriber_features()
        product_features = self.build_product_features()

        # For context matrix: we'll create representative features
        # In real training, these will be combined per recommendation
        context_features = subscriber_features.copy()

        feature_names = [col for col in context_features.columns if col != 'subscriber_id']

        logger.info(f"✓ Context matrix ready: {len(context_features)} subscribers × {len(feature_names)} features")

        return context_features, feature_names

    def save_scalers(self):
        """Save fitted scalers for inference"""
        scaler_path = self.output_dir / 'subscriber_scaler.pkl'
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.subscriber_scaler, f)

        scaler_path = self.output_dir / 'product_scaler.pkl'
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.product_scaler, f)

        logger.info("✓ Scalers saved")

    def load_scalers(self):
        """Load fitted scalers for inference"""
        scaler_path = self.output_dir / 'subscriber_scaler.pkl'
        with open(scaler_path, 'rb') as f:
            self.subscriber_scaler = pickle.load(f)

        scaler_path = self.output_dir / 'product_scaler.pkl'
        with open(scaler_path, 'rb') as f:
            self.product_scaler = pickle.load(f)

        logger.info("✓ Scalers loaded")

    @staticmethod
    def _print_feature_stats(df: pd.DataFrame, title: str):
        """Print feature statistics"""
        print(f"\n{title}:")
        print(f"  Shape: {df.shape}")
        print(f"  Missing values: {df.isnull().sum().sum()}")
        print(f"  Numeric columns: {len(df.select_dtypes(include=[np.number]).columns)}")

    def generate_report(self):
        """Generate feature engineering report"""
        logger.info("Generating feature engineering report...")

        report = []
        report.append("# Feature Engineering Report\n")

        # Subscriber features
        subscriber_df = self.build_subscriber_features()
        report.append("## Subscriber Features\n")
        report.append(f"- Total subscribers: {len(subscriber_df)}\n")
        report.append(f"- Features per subscriber: {len(subscriber_df.columns) - 1}\n")
        report.append(f"- RFM Scores: [1-5] scale\n")
        report.append(f"  - Recency: Lower is better (1-5)\n")
        report.append(f"  - Frequency: Higher is better (1-5)\n")
        report.append(f"  - Monetary: Higher is better (1-5)\n")
        report.append(f"- Categorical: subscriber_type, preferred_currency\n")
        report.append(f"- Normalized features: StandardScaler\n\n")

        # Product features
        product_df = self.build_product_features()
        report.append("## Product Features\n")
        report.append(f"- Total products: {len(product_df)}\n")
        report.append(f"- Features per product: {len(product_df.columns) - 1}\n")
        report.append(f"- Categories: DATA_BUNDLE, VOICE_BUNDLE, SMS\n")
        report.append(f"- Validity periods: DAILY, WEEKLY, MONTHLY\n")
        report.append(f"- Price tiers: 1-3 scale\n")
        report.append(f"- Normalized features: StandardScaler\n\n")

        # Feature statistics
        report.append("## Feature Statistics\n")
        report.append(f"- Subscriber features:\n")
        for col in subscriber_df.columns:
            if col != 'subscriber_id':
                report.append(f"  - {col}: mean={subscriber_df[col].mean():.3f}, std={subscriber_df[col].std():.3f}\n")

        report_text = ''.join(report)

        report_path = self.output_dir / 'feature_engineering_report.md'
        with open(report_path, 'w') as f:
            f.write(report_text)

        logger.info(f"✓ Report saved to {report_path}")

        return report_text


def main():
    """Main feature engineering pipeline"""
    import argparse

    parser = argparse.ArgumentParser(description='Feature Engineering Pipeline')
    parser.add_argument('--build', action='store_true', help='Build all features')
    parser.add_argument('--db-path', default='data/recommender.db', help='Database path')
    parser.add_argument('--output-dir', default='data', help='Output directory')
    args = parser.parse_args()

    engineer = FeatureEngineer(db_path=args.db_path, output_dir=args.output_dir)

    try:
        if args.build:
            subscriber_features = engineer.build_subscriber_features()
            product_features = engineer.build_product_features()
            context_features, feature_names = engineer.build_context_matrix()

            engineer.save_scalers()
            engineer.generate_report()

            logger.info("✅ Feature engineering completed successfully!")
            logger.info(f"   - Subscriber features: {subscriber_features.shape}")
            logger.info(f"   - Product features: {product_features.shape}")
            logger.info(f"   - Context features: {context_features.shape}")

            return 0
        else:
            parser.print_help()
            return 0

    except Exception as e:
        logger.error(f"❌ Feature engineering failed: {e}")
        return 1


if __name__ == '__main__':
    import sys
    sys.exit(main())
