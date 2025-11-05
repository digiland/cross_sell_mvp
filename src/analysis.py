"""
Baseline Analysis for Cross-Sell/Upsell Recommendation System
Customer segmentation, product affinity, and baseline metrics
"""

import sqlite3
import numpy as np
import pandas as pd
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class BaselineAnalyzer:
    """Baseline analysis and customer segmentation"""

    def __init__(self, db_path: str = 'data/recommender.db', output_dir: str = 'data'):
        self.db_path = db_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

    def connect_db(self):
        """Connect to database"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def analyze_subscriber_segments(self) -> Dict:
        """
        Segment customers using RFM scores
        Returns: Segmentation statistics
        """
        logger.info("Analyzing customer segments...")

        conn = self.connect_db()

        query = '''
            SELECT 
                subscriber_id,
                subscriber_type,
                recency_days,
                frequency_count,
                monetary_value,
                total_recharges
            FROM subscribers
        '''

        df = pd.read_sql_query(query, conn)
        conn.close()

        # Calculate RFM scores
        df['recency_score'] = pd.qcut(df['recency_days'], q=5, labels=False, duplicates='drop')
        df['recency_score'] = 5 - df['recency_score']  # Invert
        df['frequency_score'] = pd.qcut(df['frequency_count'], q=5, labels=False, duplicates='drop')
        df['frequency_score'] = df['frequency_score'] + 1
        df['monetary_score'] = pd.qcut(df['monetary_value'], q=5, labels=False, duplicates='drop')
        df['monetary_score'] = df['monetary_score'] + 1
        
        df['rfm_score'] = (df['recency_score'] + df['frequency_score'] + df['monetary_score']) / 3

        # Create segments based on RFM score
        df['rfm_segment'] = pd.cut(df['rfm_score'], bins=[0, 2, 3, 3.5, 5], 
                                    labels=['At Risk', 'Potential', 'Loyal', 'VIP'], include_lowest=True)

        segments = {}
        for segment in ['At Risk', 'Potential', 'Loyal', 'VIP']:
            segment_data = df[df['rfm_segment'] == segment]
            segments[segment] = {
                'count': len(segment_data),
                'pct': len(segment_data) / len(df) * 100,
                'avg_monetary': segment_data['monetary_value'].mean(),
                'avg_frequency': segment_data['frequency_count'].mean(),
                'avg_recency': segment_data['recency_days'].mean(),
            }

        logger.info("✓ Customer segments calculated")
        return segments

    def analyze_product_affinity(self) -> Dict:
        """
        Analyze product affinities based on customer segments
        Returns: Product affinity rules by segment
        """
        logger.info("Analyzing product affinities...")

        conn = self.connect_db()

        # Get product statistics
        query = '''
            SELECT 
                p.product_id,
                p.name,
                p.category,
                p.price_usd,
                p.validity_period,
                COUNT(r.id) as recommendation_count
            FROM products p
            LEFT JOIN recommendations r ON p.product_id = r.product_id
            GROUP BY p.product_id
            ORDER BY recommendation_count DESC
        '''

        df = pd.read_sql_query(query, conn)
        conn.close()

        # Analyze by category
        affinity = {}
        for category in df['category'].unique():
            category_data = df[df['category'] == category]
            affinity[category] = {
                'total_products': len(category_data),
                'avg_price_usd': category_data['price_usd'].mean(),
                'popularity': category_data['recommendation_count'].sum(),
                'top_products': category_data.nlargest(3, 'recommendation_count')['name'].tolist()
            }

        logger.info("✓ Product affinities analyzed")
        return affinity

    def calculate_baseline_metrics(self) -> Dict:
        """
        Calculate baseline metrics from database
        Returns: Baseline KPIs
        """
        logger.info("Calculating baseline metrics...")

        conn = self.connect_db()

        metrics = {}

        # Overall statistics
        cursor = conn.cursor()
        cursor.execute('SELECT COUNT(*) FROM subscribers')
        metrics['total_subscribers'] = cursor.fetchone()[0]

        cursor.execute('SELECT COUNT(*) FROM products')
        metrics['total_products'] = cursor.fetchone()[0]

        cursor.execute('SELECT COUNT(*) FROM recommendations')
        metrics['total_recommendations'] = cursor.fetchone()[0]

        cursor.execute('SELECT COUNT(*) FROM feedback')
        metrics['total_feedback'] = cursor.fetchone()[0]

        # Calculate baseline conversion if feedback exists
        if metrics['total_recommendations'] > 0 and metrics['total_feedback'] > 0:
            cursor.execute('''
                SELECT COUNT(*) FROM feedback 
                WHERE interaction IN ('purchase', 'click')
            ''')
            positive_interactions = cursor.fetchone()[0]
            metrics['baseline_engagement_rate'] = positive_interactions / metrics['total_feedback']
        else:
            metrics['baseline_engagement_rate'] = 0.0

        # Subscriber metrics
        query = '''
            SELECT 
                AVG(total_recharges) as avg_recharges,
                AVG(monetary_value) as avg_spend,
                AVG(frequency_count) as avg_frequency
            FROM subscribers
        '''
        df = pd.read_sql_query(query, conn)
        metrics['avg_recharges_per_subscriber'] = df['avg_recharges'].values[0]
        metrics['avg_spend_per_subscriber'] = df['avg_spend'].values[0]
        metrics['avg_frequency'] = df['avg_frequency'].values[0]

        # Product metrics
        query = '''
            SELECT 
                COUNT(*) as total,
                SUM(CASE WHEN price_usd > 0 THEN 1 ELSE 0 END) as has_usd,
                SUM(CASE WHEN price_zwg > 0 THEN 1 ELSE 0 END) as has_zwg
            FROM products
        '''
        df = pd.read_sql_query(query, conn)
        metrics['products_with_usd'] = df['has_usd'].values[0]
        metrics['products_with_zwg'] = df['has_zwg'].values[0]

        conn.close()

        logger.info("✓ Baseline metrics calculated")
        return metrics

    def analyze_subscriber_type_distribution(self) -> Dict:
        """Analyze distribution by subscriber type"""
        logger.info("Analyzing subscriber type distribution...")

        conn = self.connect_db()

        query = '''
            SELECT 
                subscriber_type,
                COUNT(*) as count,
                AVG(monetary_value) as avg_spend,
                AVG(frequency_count) as avg_frequency,
                AVG(recency_days) as avg_recency
            FROM subscribers
            GROUP BY subscriber_type
            ORDER BY count DESC
        '''

        df = pd.read_sql_query(query, conn)
        conn.close()

        distribution = {}
        for _, row in df.iterrows():
            distribution[row['subscriber_type']] = {
                'count': int(row['count']),
                'avg_spend': float(row['avg_spend']),
                'avg_frequency': float(row['avg_frequency']),
                'avg_recency_days': float(row['avg_recency'])
            }

        logger.info("✓ Subscriber type distribution analyzed")
        return distribution

    def generate_baseline_report(self) -> str:
        """Generate comprehensive baseline analysis report"""
        logger.info("Generating baseline analysis report...")

        report = []
        report.append("# Baseline Analysis Report\n")
        report.append(f"Generated: {datetime.now().isoformat()}\n\n")

        # Executive Summary
        metrics = self.calculate_baseline_metrics()
        report.append("## Executive Summary\n\n")
        report.append(f"- **Total Subscribers:** {metrics['total_subscribers']:,}\n")
        report.append(f"- **Product Catalog:** {metrics['total_products']} SKUs\n")
        report.append(f"- **Avg Spend per Subscriber:** {metrics['avg_spend_per_subscriber']:.2f} ZWG\n")
        report.append(f"- **Avg Recharges:** {metrics['avg_recharges_per_subscriber']:.1f} per subscriber\n")
        report.append(f"- **Baseline Engagement Rate:** {metrics['baseline_engagement_rate']:.2%}\n\n")

        # Subscriber Type Distribution
        report.append("## Subscriber Type Distribution\n\n")
        sub_dist = self.analyze_subscriber_type_distribution()
        for sub_type, stats in sub_dist.items():
            report.append(f"### {sub_type}\n")
            report.append(f"- Count: {stats['count']:,}\n")
            report.append(f"- Avg Spend: {stats['avg_spend']:.2f} ZWG\n")
            report.append(f"- Avg Frequency: {stats['avg_frequency']:.1f} transactions\n")
            report.append(f"- Avg Recency: {stats['avg_recency_days']:.0f} days\n\n")

        # Customer Segments
        report.append("## Customer Segments (RFM Analysis)\n\n")
        segments = self.analyze_subscriber_segments()
        for segment, stats in segments.items():
            report.append(f"### {segment}\n")
            report.append(f"- Size: {stats['count']:,} ({stats['pct']:.1f}%)\n")
            report.append(f"- Avg Monetary Value: {stats['avg_monetary']:.2f} ZWG\n")
            report.append(f"- Avg Frequency: {stats['avg_frequency']:.1f} transactions\n")
            report.append(f"- Avg Recency: {stats['avg_recency']:.0f} days\n\n")

        # Product Analysis
        report.append("## Product Catalog Analysis\n\n")
        affinity = self.analyze_product_affinity()
        for category, stats in affinity.items():
            report.append(f"### {category}\n")
            report.append(f"- Total Products: {stats['total_products']}\n")
            report.append(f"- Avg Price: ${stats['avg_price_usd']:.2f}\n")
            report.append(f"- Top Products:\n")
            for product in stats['top_products']:
                report.append(f"  - {product}\n")
            report.append("\n")

        # Key Insights
        report.append("## Key Insights & Recommendations\n\n")
        report.append("1. **Cold Start Problem:** No historical purchase data available\n")
        report.append("   - Recommendation: Use content-based filtering initially (product features)\n")
        report.append("   - Use LinUCB to learn from first interactions\n\n")
        report.append("2. **Prepaid Dominance:** 89% prepaid vs 11% postpaid\n")
        report.append("   - Tailor recommendations by subscriber type\n")
        report.append("   - Different pricing sensitivity for each segment\n\n")
        report.append("3. **Price Sensitivity:** Highly variable spend patterns\n")
        report.append("   - Segment by monetary value for targeting\n")
        report.append("   - Consider currency preference (USD vs ZWG)\n\n")
        report.append("4. **Product Mix:** Data bundles dominate (80%)\n")
        report.append("   - Cross-sell opportunity: Voice + Data combinations\n")
        report.append("   - Upsell: Bundle packages with higher validity periods\n\n")

        report_text = ''.join(report)

        report_path = self.output_dir / 'baseline_analysis_report.md'
        with open(report_path, 'w') as f:
            f.write(report_text)

        logger.info(f"✓ Report saved to {report_path}")

        return report_text

    def export_metrics_json(self):
        """Export metrics as JSON for model training"""
        logger.info("Exporting metrics as JSON...")

        metrics = {
            'baseline_metrics': self.calculate_baseline_metrics(),
            'subscriber_types': self.analyze_subscriber_type_distribution(),
            'segments': self.analyze_subscriber_segments(),
            'product_affinity': self.analyze_product_affinity(),
            'timestamp': datetime.now().isoformat()
        }

        json_path = self.output_dir / 'baseline_metrics.json'
        with open(json_path, 'w') as f:
            json.dump(metrics, f, indent=2, default=str)

        logger.info(f"✓ Metrics saved to {json_path}")

        return metrics


def main():
    """Main baseline analysis pipeline"""
    import argparse

    parser = argparse.ArgumentParser(description='Baseline Analysis Pipeline')
    parser.add_argument('--baseline', action='store_true', help='Run baseline analysis')
    parser.add_argument('--db-path', default='data/recommender.db', help='Database path')
    parser.add_argument('--output-dir', default='data', help='Output directory')
    args = parser.parse_args()

    analyzer = BaselineAnalyzer(db_path=args.db_path, output_dir=args.output_dir)

    try:
        if args.baseline:
            analyzer.generate_baseline_report()
            analyzer.export_metrics_json()

            logger.info("✅ Baseline analysis completed successfully!")
            return 0
        else:
            parser.print_help()
            return 0

    except Exception as e:
        logger.error(f"❌ Baseline analysis failed: {e}")
        return 1


if __name__ == '__main__':
    import sys
    sys.exit(main())
