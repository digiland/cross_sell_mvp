"""
Training Pipeline for LinUCB Recommender

This script simulates user interactions and trains the LinUCB model.
It includes:
- User interaction simulation
- Online learning updates
- Checkpoint saving
- Progress tracking and visualization

Usage:
    python src/train_linucb.py --simulate --iterations 10000
    python src/train_linucb.py --simulate --iterations 10000 --alpha 0.5 --checkpoint-freq 1000
"""

import argparse
import numpy as np
import sqlite3
import json
import pandas as pd
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from models.linucb import LinUCBRecommender, calculate_reward

logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SimulatedEnvironment:
    """
    Simulates user interactions for training the recommender.
    
    This creates synthetic data based on:
    - Subscriber types and spending patterns
    - Product categories and prices
    - Purchase probabilities based on relevance
    """
    
    def __init__(self, db_path: str = 'data/recommender.db'):
        self.db_path = db_path
        self.subscribers = None
        self.products = None
        self.feature_dim = None
        
        self._load_data()
    
    def _load_data(self):
        """Load subscribers and products from database."""
        conn = sqlite3.connect(self.db_path)
        
        # Load subscribers
        try:
            self.subscribers = pd.read_sql_query(
                'SELECT * FROM subscribers LIMIT 1000', 
                conn
            )
            logger.info(f"Loaded {len(self.subscribers)} subscribers")
        except Exception as e:
            logger.warning(f"Could not load subscribers: {e}")
            self.subscribers = self._generate_dummy_subscribers(1000)
        
        # Load products
        try:
            self.products = pd.read_sql_query(
                'SELECT * FROM products WHERE active = 1', 
                conn
            )
            logger.info(f"Loaded {len(self.products)} products")
        except Exception as e:
            logger.warning(f"Could not load products: {e}")
            self.products = self._generate_dummy_products(84)
        
        conn.close()
    
    def _generate_dummy_subscribers(self, n: int) -> pd.DataFrame:
        """Generate dummy subscriber data for testing."""
        logger.info(f"Generating {n} dummy subscribers")
        
        subscriber_types = ['Prepaid', 'Postpaid', 'Hybrid', 'Staff']
        currencies = ['USD', 'ZWG']
        
        return pd.DataFrame({
            'subscriber_id': range(1, n + 1),
            'subscriber_type': np.random.choice(subscriber_types, n),
            'serviceclass': np.random.choice([368, 842, 362, 334], n),
            'total_recharges': np.random.randint(1, 50, n),
            'avg_recharge_amount': np.random.uniform(1, 100, n),
            'preferred_currency': np.random.choice(currencies, n)
        })
    
    def _generate_dummy_products(self, n: int) -> pd.DataFrame:
        """Generate dummy product data for testing."""
        logger.info(f"Generating {n} dummy products")
        
        categories = ['DATA_BUNDLE', 'VOICE_BUNDLE', 'SMS']
        validity_periods = ['HOURLY', 'DAILY', 'WEEKLY', 'MONTHLY']
        
        return pd.DataFrame({
            'product_id': range(n),
            'category': np.random.choice(categories, n, p=[0.8, 0.13, 0.07]),
            'price_usd': np.random.uniform(0.5, 20, n),
            'validity_period': np.random.choice(validity_periods, n),
            'active': 1
        })
    
    def create_context_vector(self, subscriber_id: int) -> np.ndarray:
        """
        Create context feature vector for a subscriber.
        
        Features include:
        - Subscriber type (one-hot)
        - Service class (normalized)
        - Total recharges (normalized)
        - Average recharge amount (normalized)
        - Currency preference (one-hot)
        
        Returns:
        --------
        np.ndarray
            Feature vector of fixed dimension
        """
        subscriber = self.subscribers[
            self.subscribers['subscriber_id'] == subscriber_id
        ].iloc[0]
        
        features = []
        
        # Subscriber type one-hot (4 features)
        sub_types = ['Prepaid', 'Postpaid', 'Hybrid', 'Staff']
        for st in sub_types:
            features.append(1.0 if subscriber['subscriber_type'] == st else 0.0)
        
        # Service class (normalized)
        features.append(subscriber['serviceclass'] / 1000.0)
        
        # Total recharges (log-normalized)
        features.append(np.log1p(subscriber['total_recharges']))
        
        # Average recharge amount (log-normalized)
        features.append(np.log1p(subscriber['avg_recharge_amount']))
        
        # Currency preference one-hot (2 features)
        features.append(1.0 if subscriber['preferred_currency'] == 'USD' else 0.0)
        features.append(1.0 if subscriber['preferred_currency'] == 'ZWG' else 0.0)
        
        # Add random noise for exploration
        features.append(np.random.randn())
        
        return np.array(features)
    
    def get_purchase_probability(
        self, 
        subscriber_id: int, 
        product_id: int
    ) -> float:
        """
        Simulate purchase probability based on subscriber-product match.
        
        Higher probability for:
        - Matching currency
        - Appropriate price range
        - Popular categories
        
        Returns:
        --------
        float
            Purchase probability [0, 1]
        """
        subscriber = self.subscribers[
            self.subscribers['subscriber_id'] == subscriber_id
        ].iloc[0]
        product = self.products.iloc[product_id]
        
        base_prob = 0.02  # Base 2% conversion rate
        
        # Boost for DATA_BUNDLE (most popular)
        if product['category'] == 'DATA_BUNDLE':
            base_prob *= 1.5
        
        # Boost for affordable products
        avg_spend = subscriber['avg_recharge_amount']
        if product['price_usd'] <= avg_spend * 0.3:
            base_prob *= 1.3
        elif product['price_usd'] > avg_spend:
            base_prob *= 0.5
        
        # Boost for Prepaid customers on cheaper bundles
        if subscriber['subscriber_type'] == 'Prepaid' and product['price_usd'] < 5:
            base_prob *= 1.2
        
        # Cap at reasonable conversion rate
        return min(base_prob, 0.15)
    
    def simulate_interaction(
        self, 
        subscriber_id: int, 
        product_id: int
    ) -> Tuple[str, float]:
        """
        Simulate user interaction with recommended product.
        
        Returns:
        --------
        tuple
            (interaction_type, reward)
        """
        purchase_prob = self.get_purchase_probability(subscriber_id, product_id)
        product = self.products.iloc[product_id]
        
        rand = np.random.random()
        
        if rand < purchase_prob:
            interaction = 'purchase'
            reward = calculate_reward(interaction, product['price_usd'])
        elif rand < purchase_prob + 0.05:
            interaction = 'view'
            reward = calculate_reward(interaction)
        elif rand < purchase_prob + 0.10:
            interaction = 'click'
            reward = calculate_reward(interaction)
        elif rand < 0.95:
            interaction = 'ignore'
            reward = calculate_reward(interaction)
        else:
            interaction = 'dismiss'
            reward = calculate_reward(interaction)
        
        return interaction, reward


def train_linucb(
    n_iterations: int,
    alpha: float = 0.5,
    checkpoint_freq: int = 1000,
    db_path: str = 'data/recommender.db',
    simulate: bool = True
):
    """
    Train LinUCB model with simulated interactions.
    
    Parameters:
    -----------
    n_iterations : int
        Number of training iterations
    alpha : float
        Exploration parameter for LinUCB
    checkpoint_freq : int
        Save checkpoint every N iterations
    db_path : str
        Path to SQLite database
    simulate : bool
        Whether to use simulated data
    """
    logger.info("=" * 60)
    logger.info("LinUCB Training Pipeline")
    logger.info("=" * 60)
    logger.info(f"Iterations: {n_iterations}")
    logger.info(f"Alpha: {alpha}")
    logger.info(f"Checkpoint frequency: {checkpoint_freq}")
    logger.info(f"Database: {db_path}")
    logger.info("=" * 60)
    
    # Initialize environment
    env = SimulatedEnvironment(db_path)
    
    # Determine feature dimension from first context
    sample_context = env.create_context_vector(
        env.subscribers['subscriber_id'].iloc[0]
    )
    n_features = len(sample_context)
    n_products = len(env.products)
    
    logger.info(f"Feature dimension: {n_features}")
    logger.info(f"Number of products: {n_products}")
    
    # Initialize LinUCB recommender
    recommender = LinUCBRecommender(
        n_features=n_features,
        n_products=n_products,
        alpha=alpha,
        db_path=db_path
    )
    
    # Training loop
    metrics = {
        'iterations': [],
        'cumulative_reward': [],
        'purchases': [],
        'views': [],
        'clicks': [],
        'ignores': [],
        'dismissals': [],
        'avg_reward': []
    }
    
    cumulative_reward = 0.0
    interaction_counts = {
        'purchase': 0,
        'view': 0,
        'click': 0,
        'ignore': 0,
        'dismiss': 0
    }
    
    logger.info("\nStarting training...")
    
    for iteration in range(1, n_iterations + 1):
        # Sample random subscriber
        subscriber_id = env.subscribers['subscriber_id'].sample(1).iloc[0]
        
        # Create context
        context = env.create_context_vector(subscriber_id)
        
        # Get recommendation
        recommendations = recommender.recommend(context, top_k=1)
        product_id = recommendations[0][0]
        
        # Simulate interaction
        interaction, reward = env.simulate_interaction(subscriber_id, product_id)
        
        # Update model
        recommender.update(context, product_id, reward)
        
        # Track metrics
        cumulative_reward += reward
        interaction_counts[interaction] += 1
        
        # Log progress
        if iteration % 100 == 0:
            avg_reward = cumulative_reward / iteration
            conversion_rate = interaction_counts['purchase'] / iteration
            
            logger.info(
                f"Iteration {iteration:6d} | "
                f"Avg Reward: {avg_reward:.4f} | "
                f"Conversion: {conversion_rate:.2%} | "
                f"Purchases: {interaction_counts['purchase']:4d}"
            )
            
            # Record metrics
            metrics['iterations'].append(iteration)
            metrics['cumulative_reward'].append(cumulative_reward)
            metrics['purchases'].append(interaction_counts['purchase'])
            metrics['views'].append(interaction_counts['view'])
            metrics['clicks'].append(interaction_counts['click'])
            metrics['ignores'].append(interaction_counts['ignore'])
            metrics['dismissals'].append(interaction_counts['dismiss'])
            metrics['avg_reward'].append(avg_reward)
        
        # Save checkpoint
        if iteration % checkpoint_freq == 0:
            version = iteration // checkpoint_freq
            recommender.save_checkpoint(version)
            logger.info(f"📦 Checkpoint {version} saved at iteration {iteration}")
    
    # Final statistics
    logger.info("\n" + "=" * 60)
    logger.info("Training Complete!")
    logger.info("=" * 60)
    logger.info(f"Total Iterations: {n_iterations}")
    logger.info(f"Total Reward: {cumulative_reward:.2f}")
    logger.info(f"Average Reward: {cumulative_reward / n_iterations:.4f}")
    logger.info(f"Purchases: {interaction_counts['purchase']} ({interaction_counts['purchase'] / n_iterations:.2%})")
    logger.info(f"Views: {interaction_counts['view']}")
    logger.info(f"Clicks: {interaction_counts['click']}")
    logger.info(f"Ignores: {interaction_counts['ignore']}")
    logger.info(f"Dismissals: {interaction_counts['dismiss']}")
    
    # Save final checkpoint
    recommender.save_checkpoint(version=999)
    logger.info(f"\n✅ Final checkpoint saved (version 999)")
    
    # Save metrics
    metrics_path = Path('data') / 'linucb_training_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"📊 Metrics saved to {metrics_path}")
    
    # Print model statistics
    stats = recommender.get_statistics()
    logger.info("\n" + "=" * 60)
    logger.info("Model Statistics:")
    logger.info("=" * 60)
    for key, value in stats.items():
        logger.info(f"{key}: {value}")
    
    return recommender, metrics


def main():
    parser = argparse.ArgumentParser(
        description='Train LinUCB recommender system'
    )
    
    parser.add_argument(
        '--simulate',
        action='store_true',
        help='Use simulated user interactions'
    )
    
    parser.add_argument(
        '--iterations',
        type=int,
        default=10000,
        help='Number of training iterations (default: 10000)'
    )
    
    parser.add_argument(
        '--alpha',
        type=float,
        default=0.5,
        help='Exploration parameter (default: 0.5)'
    )
    
    parser.add_argument(
        '--checkpoint-freq',
        type=int,
        default=1000,
        help='Checkpoint save frequency (default: 1000)'
    )
    
    parser.add_argument(
        '--db-path',
        type=str,
        default='data/recommender.db',
        help='Path to SQLite database (default: data/recommender.db)'
    )
    
    args = parser.parse_args()
    
    if not args.simulate:
        logger.error("Only --simulate mode is currently supported")
        sys.exit(1)
    
    # Check if database exists
    if not Path(args.db_path).exists():
        logger.warning(f"Database {args.db_path} not found. Will use dummy data.")
    
    # Train model
    try:
        recommender, metrics = train_linucb(
            n_iterations=args.iterations,
            alpha=args.alpha,
            checkpoint_freq=args.checkpoint_freq,
            db_path=args.db_path,
            simulate=args.simulate
        )
        
        logger.info("\n🎉 Training completed successfully!")
        
    except KeyboardInterrupt:
        logger.info("\n⚠️  Training interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"\n❌ Training failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
