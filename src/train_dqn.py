"""
Training Pipeline for DQN Recommender

This script trains the DQN model using episode-based reinforcement learning.
It includes:
- Episode-based simulation
- Experience replay
- Target network updates
- PyTorch model checkpoints
- Progress tracking and visualization

Usage:
    python src/train_dqn.py --simulate --episodes 1000
    python src/train_dqn.py --simulate --episodes 1000 --epsilon 1.0 --checkpoint-freq 100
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

from models.dqn import DQNRecommender, calculate_reward

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SimulatedEnvironment:
    """
    Simulates user interactions for training the DQN recommender.
    
    This creates synthetic episodes where:
    - Each episode represents a customer session
    - Multiple recommendations happen in a session
    - Rewards are based on purchase probability
    """
    
    def __init__(self, db_path: str = 'data/recommender.db'):
        self.db_path = db_path
        self.subscribers = None
        self.products = None
        self.current_subscriber = None
        self.step_count = 0
        self.max_steps_per_episode = 5  # Recommendations per session
        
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
    
    def reset(self) -> np.ndarray:
        """
        Reset environment for new episode.
        
        Returns:
        --------
        np.ndarray
            Initial state
        """
        # Select random subscriber
        self.current_subscriber = self.subscribers.sample(1).iloc[0]
        self.step_count = 0
        
        return self.get_state()
    
    def get_state(self) -> np.ndarray:
        """
        Get current state vector.
        
        Returns:
        --------
        np.ndarray
            State feature vector
        """
        features = []
        
        # Subscriber type one-hot (4 features)
        sub_types = ['Prepaid', 'Postpaid', 'Hybrid', 'Staff']
        for st in sub_types:
            features.append(1.0 if self.current_subscriber['subscriber_type'] == st else 0.0)
        
        # Service class (normalized)
        features.append(self.current_subscriber['serviceclass'] / 1000.0)
        
        # Total recharges (log-normalized)
        features.append(np.log1p(self.current_subscriber['total_recharges']))
        
        # Average recharge amount (log-normalized)
        features.append(np.log1p(self.current_subscriber['avg_recharge_amount']))
        
        # Currency preference one-hot (2 features)
        features.append(1.0 if self.current_subscriber['preferred_currency'] == 'USD' else 0.0)
        features.append(1.0 if self.current_subscriber['preferred_currency'] == 'ZWG' else 0.0)
        
        # Session progress (normalized)
        features.append(self.step_count / self.max_steps_per_episode)
        
        return np.array(features)
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute action and return result.
        
        Parameters:
        -----------
        action : int
            Product ID to recommend
            
        Returns:
        --------
        tuple
            (next_state, reward, done, info)
        """
        # Get purchase probability
        purchase_prob = self._get_purchase_probability(action)
        product = self.products.iloc[action]
        
        # Simulate interaction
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
        
        # Update step count
        self.step_count += 1
        done = self.step_count >= self.max_steps_per_episode
        
        # Get next state
        next_state = self.get_state()
        
        # Info dictionary
        info = {
            'interaction': interaction,
            'product_id': action,
            'subscriber_id': int(self.current_subscriber['subscriber_id'])
        }
        
        return next_state, reward, done, info
    
    def _get_purchase_probability(self, product_id: int) -> float:
        """
        Calculate purchase probability for product.
        
        Parameters:
        -----------
        product_id : int
            Product ID
            
        Returns:
        --------
        float
            Purchase probability
        """
        product = self.products.iloc[product_id]
        
        base_prob = 0.02  # Base 2% conversion rate
        
        # Boost for DATA_BUNDLE (most popular)
        if product['category'] == 'DATA_BUNDLE':
            base_prob *= 1.5
        
        # Boost for affordable products
        avg_spend = self.current_subscriber['avg_recharge_amount']
        if product['price_usd'] <= avg_spend * 0.3:
            base_prob *= 1.3
        elif product['price_usd'] > avg_spend:
            base_prob *= 0.5
        
        # Boost for Prepaid customers on cheaper bundles
        if self.current_subscriber['subscriber_type'] == 'Prepaid' and product['price_usd'] < 5:
            base_prob *= 1.2
        
        return min(base_prob, 0.15)


def train_dqn(
    n_episodes: int,
    epsilon: float = 1.0,
    checkpoint_freq: int = 100,
    db_path: str = 'data/recommender.db',
    checkpoint_dir: str = 'models',
    simulate: bool = True
):
    """
    Train DQN model with simulated episodes.
    
    Parameters:
    -----------
    n_episodes : int
        Number of training episodes
    epsilon : float
        Initial exploration rate
    checkpoint_freq : int
        Save checkpoint every N episodes
    db_path : str
        Path to SQLite database
    checkpoint_dir : str
        Directory for model checkpoints
    simulate : bool
        Whether to use simulated data
    """
    logger.info("=" * 60)
    logger.info("DQN Training Pipeline")
    logger.info("=" * 60)
    logger.info(f"Episodes: {n_episodes}")
    logger.info(f"Initial Epsilon: {epsilon}")
    logger.info(f"Checkpoint frequency: {checkpoint_freq}")
    logger.info(f"Database: {db_path}")
    logger.info(f"Checkpoint dir: {checkpoint_dir}")
    logger.info("=" * 60)
    
    # Initialize environment
    env = SimulatedEnvironment(db_path)
    
    # Determine state dimension
    sample_state = env.reset()
    state_dim = len(sample_state)
    n_products = len(env.products)
    
    logger.info(f"State dimension: {state_dim}")
    logger.info(f"Number of products: {n_products}")
    
    # Initialize DQN recommender
    recommender = DQNRecommender(
        state_dim=state_dim,
        n_products=n_products,
        db_path=db_path,
        epsilon=epsilon
    )
    
    # Training metrics
    metrics = {
        'episodes': [],
        'total_rewards': [],
        'avg_rewards': [],
        'epsilon': [],
        'avg_loss': [],
        'purchases': [],
        'views': [],
        'clicks': []
    }
    
    episode_rewards = []
    interaction_counts = {
        'purchase': 0,
        'view': 0,
        'click': 0,
        'ignore': 0,
        'dismiss': 0
    }
    
    logger.info("\nStarting training...")
    
    for episode in range(1, n_episodes + 1):
        # Reset environment
        state = env.reset()
        episode_reward = 0.0
        done = False
        
        # Run episode
        while not done:
            # Get recommendation (action)
            recommendations = recommender.recommend(state, top_k=1)
            action = recommendations[0][0]
            
            # Execute action
            next_state, reward, done, info = env.step(action)
            
            # Update recommender
            loss = recommender.update(state, action, reward, next_state, done)
            
            # Track metrics
            episode_reward += reward
            interaction_counts[info['interaction']] += 1
            
            # Move to next state
            state = next_state
        
        # Record episode reward
        episode_rewards.append(episode_reward)
        
        # Log progress
        if episode % 10 == 0:
            avg_reward = np.mean(episode_rewards[-100:]) if len(episode_rewards) >= 100 else np.mean(episode_rewards)
            conversion_rate = interaction_counts['purchase'] / (episode * env.max_steps_per_episode)
            
            stats = recommender.get_statistics()
            
            logger.info(
                f"Episode {episode:4d} | "
                f"Avg Reward: {avg_reward:.4f} | "
                f"Epsilon: {stats['epsilon']:.3f} | "
                f"Conversion: {conversion_rate:.2%} | "
                f"Purchases: {interaction_counts['purchase']:4d} | "
                f"Memory: {stats['memory_size']:5d}"
            )
            
            # Record metrics
            metrics['episodes'].append(episode)
            metrics['total_rewards'].append(sum(episode_rewards))
            metrics['avg_rewards'].append(avg_reward)
            metrics['epsilon'].append(stats['epsilon'])
            metrics['avg_loss'].append(stats['avg_loss'])
            metrics['purchases'].append(interaction_counts['purchase'])
            metrics['views'].append(interaction_counts['view'])
            metrics['clicks'].append(interaction_counts['click'])
        
        # Save checkpoint
        if episode % checkpoint_freq == 0:
            version = episode // checkpoint_freq
            recommender.save_checkpoint(version, checkpoint_dir=checkpoint_dir)
            logger.info(f"📦 Checkpoint {version} saved at episode {episode}")
    
    # Final statistics
    logger.info("\n" + "=" * 60)
    logger.info("Training Complete!")
    logger.info("=" * 60)
    logger.info(f"Total Episodes: {n_episodes}")
    logger.info(f"Total Reward: {sum(episode_rewards):.2f}")
    logger.info(f"Average Reward per Episode: {np.mean(episode_rewards):.4f}")
    logger.info(f"Final Epsilon: {recommender.epsilon:.3f}")
    logger.info(f"Purchases: {interaction_counts['purchase']} ({interaction_counts['purchase'] / (n_episodes * env.max_steps_per_episode):.2%})")
    logger.info(f"Views: {interaction_counts['view']}")
    logger.info(f"Clicks: {interaction_counts['click']}")
    logger.info(f"Ignores: {interaction_counts['ignore']}")
    logger.info(f"Dismissals: {interaction_counts['dismiss']}")
    
    # Save final checkpoint
    recommender.save_checkpoint(version=999, checkpoint_dir=checkpoint_dir)
    logger.info(f"\n✅ Final checkpoint saved (version 999)")
    
    # Save metrics
    metrics_path = Path('data') / 'dqn_training_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"📊 Metrics saved to {metrics_path}")
    
    # Print model statistics
    stats = recommender.get_statistics()
    logger.info("\n" + "=" * 60)
    logger.info("Model Statistics:")
    logger.info("=" * 60)
    for key, value in stats.items():
        if isinstance(value, float):
            logger.info(f"{key}: {value:.4f}")
        else:
            logger.info(f"{key}: {value}")
    
    return recommender, metrics


def main():
    parser = argparse.ArgumentParser(
        description='Train DQN recommender system'
    )
    
    parser.add_argument(
        '--simulate',
        action='store_true',
        help='Use simulated user interactions'
    )
    
    parser.add_argument(
        '--episodes',
        type=int,
        default=1000,
        help='Number of training episodes (default: 1000)'
    )
    
    parser.add_argument(
        '--epsilon',
        type=float,
        default=1.0,
        help='Initial exploration rate (default: 1.0)'
    )
    
    parser.add_argument(
        '--checkpoint-freq',
        type=int,
        default=100,
        help='Checkpoint save frequency (default: 100)'
    )
    
    parser.add_argument(
        '--db-path',
        type=str,
        default='data/recommender.db',
        help='Path to SQLite database (default: data/recommender.db)'
    )
    
    parser.add_argument(
        '--checkpoint-dir',
        type=str,
        default='models',
        help='Directory for model checkpoints (default: models)'
    )
    
    args = parser.parse_args()
    
    if not args.simulate:
        logger.error("Only --simulate mode is currently supported")
        sys.exit(1)
    
    # Check if database exists
    if not Path(args.db_path).exists():
        logger.warning(f"Database {args.db_path} not found. Will use dummy data.")
    
    # Create checkpoint directory
    Path(args.checkpoint_dir).mkdir(exist_ok=True, parents=True)
    
    # Train model
    try:
        recommender, metrics = train_dqn(
            n_episodes=args.episodes,
            epsilon=args.epsilon,
            checkpoint_freq=args.checkpoint_freq,
            db_path=args.db_path,
            checkpoint_dir=args.checkpoint_dir,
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
