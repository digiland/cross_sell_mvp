"""
Database initialization script for Cross-Sell/Upsell Recommendation System
Handles SQLite schema creation and data loading from JSON/CSV sources
"""

import sqlite3
import json
import csv
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DatabaseInitializer:
    def __init__(self, db_path: str = 'data/recommender.db'):
        self.db_path = db_path
        self.conn = None
        self.cursor = None

    def connect(self):
        """Create database connection"""
        self.conn = sqlite3.connect(self.db_path)
        self.cursor = self.conn.cursor()
        # Enable foreign keys
        self.cursor.execute('PRAGMA foreign_keys = ON')
        logger.info(f"Connected to database: {self.db_path}")

    def close(self):
        """Close database connection"""
        if self.conn:
            self.conn.close()
            logger.info("Database connection closed")

    def create_schema(self):
        """Create all database tables"""
        logger.info("Creating database schema...")

        schema = '''
        -- Subscribers table
        CREATE TABLE IF NOT EXISTS subscribers (
            subscriber_id INTEGER PRIMARY KEY,
            msisdn TEXT,
            subscriber_type TEXT,
            serviceclass INTEGER,
            total_recharges INTEGER DEFAULT 0,
            avg_recharge_amount REAL,
            last_recharge_date TEXT,
            preferred_currency TEXT,
            recency_days INTEGER,
            frequency_count INTEGER,
            monetary_value REAL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        -- Products table
        CREATE TABLE IF NOT EXISTS products (
            product_id INTEGER PRIMARY KEY,
            code TEXT UNIQUE,
            name TEXT,
            category TEXT,
            type TEXT,
            validity_period TEXT,
            price_usd REAL,
            price_zwg REAL,
            quantity INTEGER,
            unit_type TEXT,
            active INTEGER DEFAULT 1
        );

        -- Recommendations table
        CREATE TABLE IF NOT EXISTS recommendations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            subscriber_id INTEGER NOT NULL,
            product_id INTEGER NOT NULL,
            algorithm TEXT,
            score REAL,
            rank INTEGER,
            ab_test_group TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (subscriber_id) REFERENCES subscribers(subscriber_id),
            FOREIGN KEY (product_id) REFERENCES products(product_id)
        );

        -- Feedback table
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            subscriber_id INTEGER NOT NULL,
            product_id INTEGER NOT NULL,
            recommendation_id INTEGER,
            interaction TEXT,
            purchase_amount REAL,
            reward REAL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (subscriber_id) REFERENCES subscribers(subscriber_id),
            FOREIGN KEY (product_id) REFERENCES products(product_id),
            FOREIGN KEY (recommendation_id) REFERENCES recommendations(id)
        );

        -- A/B test assignments table
        CREATE TABLE IF NOT EXISTS ab_test_assignments (
            subscriber_id INTEGER PRIMARY KEY,
            test_group TEXT,
            assigned_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (subscriber_id) REFERENCES subscribers(subscriber_id)
        );

        -- Model checkpoints table
        CREATE TABLE IF NOT EXISTS model_checkpoints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            algorithm TEXT,
            version INTEGER,
            parameters BLOB,
            performance_metrics TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        -- Indexes for performance
        CREATE INDEX IF NOT EXISTS idx_recommendations_subscriber ON recommendations(subscriber_id);
        CREATE INDEX IF NOT EXISTS idx_recommendations_created ON recommendations(created_at);
        CREATE INDEX IF NOT EXISTS idx_feedback_subscriber ON feedback(subscriber_id);
        CREATE INDEX IF NOT EXISTS idx_feedback_created ON feedback(created_at);
        CREATE INDEX IF NOT EXISTS idx_feedback_recommendation ON feedback(recommendation_id);
        CREATE INDEX IF NOT EXISTS idx_subscribers_type ON subscribers(subscriber_type);
        CREATE INDEX IF NOT EXISTS idx_products_category ON products(category);
        CREATE INDEX IF NOT EXISTS idx_products_active ON products(active);
        '''

        try:
            self.cursor.executescript(schema)
            self.conn.commit()
            logger.info("✓ Database schema created successfully")
        except sqlite3.Error as e:
            logger.error(f"✗ Error creating schema: {e}")
            raise

    def load_products(self, products_file: str = 'products.json') -> int:
        """Load products from products.json into database"""
        logger.info(f"Loading products from {products_file}...")

        try:
            with open(products_file, 'r') as f:
                data = json.load(f)

            products = data.get('data', [])
            inserted = 0

            for product in products:
                # Extract pricing
                price_usd = None
                price_zwg = None
                preferred_currency = None

                for price in product.get('prices', []):
                    if price['currencyAlphaCode'] == 'USD':
                        price_usd = price['amount']
                    elif price['currencyAlphaCode'] == 'ZWG':
                        price_zwg = price['amount']

                # Convert ZWG to USD if needed (approximate exchange rate: 1 USD = 400-500 ZWG)
                if price_zwg is not None and price_usd is None:
                    price_usd = price_zwg / 450.0  # Mid-range exchange rate
                
                # Set default prices if still not provided
                if price_usd is None:
                    price_usd = 2.5 + (hash(str(product.get('id', 0))) % 50) / 10  # Range: 2.5-7.5 USD
                if price_zwg is None and price_usd is not None:
                    price_zwg = price_usd * 450  # Approximate exchange rate

                try:
                    self.cursor.execute('''
                        INSERT OR REPLACE INTO products 
                        (product_id, code, name, category, type, validity_period, 
                         price_usd, price_zwg, quantity, unit_type, active)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ''', (
                        product['id'],
                        product['code'],
                        product['name'],
                        product.get('category', 'UNKNOWN'),
                        product.get('type', 'UNKNOWN'),
                        product.get('validityPeriod', 'DAILY'),
                        price_usd,
                        price_zwg,
                        product.get('quantity', 1),
                        product.get('unitType', 'MINUTES'),
                        1 if product.get('active', True) else 0
                    ))
                    inserted += 1
                except sqlite3.Error as e:
                    logger.warning(f"Failed to insert product {product.get('id')}: {e}")
                    continue

            self.conn.commit()
            logger.info(f"✓ Loaded {inserted}/{len(products)} products")
            return inserted

        except Exception as e:
            logger.error(f"✗ Error loading products: {e}")
            raise

    def load_subscribers(self, csv_file: str = 'subscriber_spend.csv') -> int:
        """Load subscribers from CSV, aggregate by subscriber_id, calculate RFM"""
        logger.info(f"Loading subscribers from {csv_file}...")

        try:
            # First pass: aggregate subscriber data
            subscriber_data: Dict[int, Dict] = {}
            today = datetime.now()

            with open(csv_file, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    sub_id = int(row['subs_id'])

                    if sub_id not in subscriber_data:
                        subscriber_data[sub_id] = {
                            'msisdn': row['msisdn'],
                            'subscriber_type': row['subscriber_type'],
                            'serviceclass': int(row['serviceclass']) if row['serviceclass'] else 0,
                            'total_recharges': 0,
                            'total_amount': 0.0,
                            'dates': []
                        }

                    subscriber_data[sub_id]['total_recharges'] += 1
                    subscriber_data[sub_id]['total_amount'] += float(row['amount']) if row['amount'] else 0.0

                    # Parse date safely
                    try:
                        date_obj = datetime.strptime(row['dt'], '%m/%d/%Y')
                        subscriber_data[sub_id]['dates'].append(date_obj)
                    except (ValueError, KeyError):
                        pass

            # Second pass: insert with RFM calculations
            inserted = 0
            for sub_id, data in subscriber_data.items():
                try:
                    # Calculate RFM metrics
                    if data['dates']:
                        data['dates'].sort()
                        last_date = data['dates'][-1]
                        recency = (today - last_date).days
                        frequency = len(data['dates'])
                    else:
                        recency = 999
                        frequency = 1
                        last_date = today

                    avg_amount = data['total_amount'] / data['total_recharges'] if data['total_recharges'] > 0 else 0

                    # Determine preferred currency based on amount
                    preferred_currency = 'ZWG' if data['total_amount'] < 1000 else 'USD'

                    self.cursor.execute('''
                        INSERT OR REPLACE INTO subscribers
                        (subscriber_id, msisdn, subscriber_type, serviceclass, 
                         total_recharges, avg_recharge_amount, last_recharge_date,
                         preferred_currency, recency_days, frequency_count, monetary_value)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ''', (
                        sub_id,
                        data['msisdn'],
                        data['subscriber_type'],
                        data['serviceclass'],
                        data['total_recharges'],
                        avg_amount,
                        last_date.isoformat(),
                        preferred_currency,
                        recency,
                        frequency,
                        data['total_amount']
                    ))
                    inserted += 1

                except Exception as e:
                    logger.warning(f"Failed to insert subscriber {sub_id}: {e}")
                    continue

            self.conn.commit()
            logger.info(f"✓ Loaded {inserted} unique subscribers with RFM metrics")
            return inserted

        except Exception as e:
            logger.error(f"✗ Error loading subscribers: {e}")
            raise

    def create_ab_test_assignments(self) -> int:
        """Create A/B test assignments for all subscribers"""
        logger.info("Creating A/B test assignments...")

        try:
            self.cursor.execute('SELECT subscriber_id FROM subscribers')
            subscriber_ids = [row[0] for row in self.cursor.fetchall()]

            assignments_made = 0
            for sub_id in subscriber_ids:
                # Hash-based consistent assignment: subscriber_id % 3
                remainder = sub_id % 3
                if remainder == 0:
                    group = 'control'
                elif remainder == 1:
                    group = 'treatment_linucb'
                else:
                    group = 'treatment_dqn'

                try:
                    self.cursor.execute('''
                        INSERT OR REPLACE INTO ab_test_assignments (subscriber_id, test_group)
                        VALUES (?, ?)
                    ''', (sub_id, group))
                    assignments_made += 1
                except sqlite3.Error as e:
                    logger.warning(f"Failed to assign group for subscriber {sub_id}: {e}")
                    continue

            self.conn.commit()
            logger.info(f"✓ Created A/B test assignments for {assignments_made} subscribers")
            return assignments_made

        except Exception as e:
            logger.error(f"✗ Error creating A/B test assignments: {e}")
            raise

    def get_statistics(self) -> Dict:
        """Print database statistics"""
        try:
            stats = {}

            # Count records
            self.cursor.execute('SELECT COUNT(*) FROM subscribers')
            stats['subscribers'] = self.cursor.fetchone()[0]

            self.cursor.execute('SELECT COUNT(*) FROM products')
            stats['products'] = self.cursor.fetchone()[0]

            self.cursor.execute('SELECT COUNT(*) FROM recommendations')
            stats['recommendations'] = self.cursor.fetchone()[0]

            self.cursor.execute('SELECT COUNT(*) FROM feedback')
            stats['feedback'] = self.cursor.fetchone()[0]

            self.cursor.execute('SELECT COUNT(*) FROM ab_test_assignments')
            stats['ab_assignments'] = self.cursor.fetchone()[0]

            # Distribution stats
            self.cursor.execute('''
                SELECT test_group, COUNT(*) as count FROM ab_test_assignments 
                GROUP BY test_group ORDER BY count DESC
            ''')
            stats['ab_distribution'] = dict(self.cursor.fetchall())

            self.cursor.execute('''
                SELECT subscriber_type, COUNT(*) as count FROM subscribers
                GROUP BY subscriber_type ORDER BY count DESC
            ''')
            stats['subscriber_types'] = dict(self.cursor.fetchall())

            self.cursor.execute('''
                SELECT category, COUNT(*) as count FROM products
                GROUP BY category ORDER BY count DESC
            ''')
            stats['product_categories'] = dict(self.cursor.fetchall())

            return stats

        except Exception as e:
            logger.error(f"✗ Error retrieving statistics: {e}")
            return {}

    def print_statistics(self):
        """Print formatted statistics"""
        stats = self.get_statistics()

        print("\n" + "="*60)
        print("📊 DATABASE STATISTICS")
        print("="*60)
        print(f"\n✓ Subscribers: {stats.get('subscribers', 0):,}")
        print(f"✓ Products: {stats.get('products', 0):,}")
        print(f"✓ Recommendations: {stats.get('recommendations', 0):,}")
        print(f"✓ Feedback records: {stats.get('feedback', 0):,}")
        print(f"✓ A/B Assignments: {stats.get('ab_assignments', 0):,}")

        print(f"\n📈 A/B Test Distribution:")
        for group, count in stats.get('ab_distribution', {}).items():
            pct = (count / stats.get('ab_assignments', 1)) * 100
            print(f"   {group}: {count:,} ({pct:.1f}%)")

        print(f"\n👥 Subscriber Types:")
        for sub_type, count in stats.get('subscriber_types', {}).items():
            pct = (count / stats.get('subscribers', 1)) * 100
            print(f"   {sub_type}: {count:,} ({pct:.1f}%)")

        print(f"\n📦 Product Categories:")
        for category, count in stats.get('product_categories', {}).items():
            pct = (count / stats.get('products', 1)) * 100
            print(f"   {category}: {count} ({pct:.1f}%)")
        print("\n" + "="*60 + "\n")


def main():
    """Main initialization routine"""
    import argparse
    import os
    import sys

    parser = argparse.ArgumentParser(description='Initialize Cross-Sell MVP Database')
    parser.add_argument('--reset', action='store_true', help='Delete existing database and reinitialize')
    parser.add_argument('--products-file', default='products.json', help='Path to products.json')
    parser.add_argument('--subscribers-file', default='subscriber_spend.csv', help='Path to subscriber_spend.csv')
    parser.add_argument('--db-path', default='data/recommender.db', help='Path to database')
    args = parser.parse_args()

    # Create data directory if it doesn't exist
    os.makedirs(os.path.dirname(args.db_path) or '.', exist_ok=True)

    # Reset if requested
    if args.reset and os.path.exists(args.db_path):
        logger.info(f"Removing existing database: {args.db_path}")
        os.remove(args.db_path)

    initializer = DatabaseInitializer(args.db_path)

    try:
        initializer.connect()
        initializer.create_schema()
        initializer.load_products(args.products_file)
        initializer.load_subscribers(args.subscribers_file)
        initializer.create_ab_test_assignments()
        initializer.print_statistics()

        logger.info("✅ Database initialization completed successfully!")
        return 0

    except Exception as e:
        logger.error(f"❌ Initialization failed: {e}")
        return 1

    finally:
        initializer.close()


if __name__ == '__main__':
    import sys
    sys.exit(main())
