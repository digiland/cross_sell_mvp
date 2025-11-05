"""
Hyperparameter Tuning for Recommender Systems

This script performs grid search hyperparameter optimization for:
- LinUCB: alpha (exploration rate)
- DQN: learning rate, batch size, epsilon decay

Logs all results and identifies best configurations.

Usage:
    python src/tune.py --model linucb --param alpha --range 0.1,1.0,0.1
    python src/tune.py --model dqn --param lr --range 0.0001,0.01,log
    python src/tune.py --model dqn --param batch_size --values 16,32,64,128
"""

import argparse
import numpy as np
import pandas as pd
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Any
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from models.linucb import LinUCBRecommender, calculate_reward
from models.dqn import DQNRecommender

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SimulatedEnvironment:
    """Simulated environment for tuning."""
    
    def __init__(self, db_path: str = 'data/recommender.db', n_subscribers: int = 500):
        self.db_path = db_path
        self.n_subscribers = n_subscribers
        self._generate_data()
    
    def _generate_data(self):
        """Generate subscriber and product data."""
        subscriber_types = ['Prepaid', 'Postpaid', 'Hybrid', 'Staff']
        currencies = ['USD', 'ZWG']
        
        self.subscribers = pd.DataFrame({
            'subscriber_id': range(1, self.n_subscribers + 1),
            'subscriber_type': np.random.choice(subscriber_types, self.n_subscribers),
            'serviceclass': np.random.choice([368, 842, 362, 334], self.n_subscribers),
            'total_recharges': np.random.randint(1, 50, self.n_subscribers),
            'avg_recharge_amount': np.random.uniform(1, 100, self.n_subscribers),
            'preferred_currency': np.random.choice(currencies, self.n_subscribers)
        })
        
        categories = ['DATA_BUNDLE', 'VOICE_BUNDLE', 'SMS']
        self.products = pd.DataFrame({
            'product_id': range(84),
            'category': np.random.choice(categories, 84, p=[0.8, 0.13, 0.07]),
            'price_usd': np.random.uniform(0.5, 20, 84),
            'active': 1
        })
    
    def get_state(self, subscriber_id: int) -> np.ndarray:
        """Get state vector for subscriber."""
        subscriber = self.subscribers[self.subscribers['subscriber_id'] == subscriber_id].iloc[0]
        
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
        
        # Random noise
        features.append(np.random.randn())
        
        return np.array(features)
    
    def get_purchase_probability(self, subscriber_id: int, product_id: int) -> float:
        """Calculate purchase probability."""
        subscriber = self.subscribers[self.subscribers['subscriber_id'] == subscriber_id].iloc[0]
        product = self.products.iloc[product_id]
        
        base_prob = 0.02
        
        if product['category'] == 'DATA_BUNDLE':
            base_prob *= 1.5
        
        avg_spend = subscriber['avg_recharge_amount']
        if product['price_usd'] <= avg_spend * 0.3:
            base_prob *= 1.3
        elif product['price_usd'] > avg_spend:
            base_prob *= 0.5
        
        if subscriber['subscriber_type'] == 'Prepaid' and product['price_usd'] < 5:
            base_prob *= 1.2
        
        return min(base_prob, 0.15)
    
    def simulate_interaction(self, subscriber_id: int, product_id: int) -> Tuple[str, float, float]:
        """Simulate user interaction."""
        purchase_prob = self.get_purchase_probability(subscriber_id, product_id)
        product = self.products.iloc[product_id]
        
        rand = np.random.random()
        
        if rand < purchase_prob:
            interaction = 'purchase'
            reward = calculate_reward(interaction, product['price_usd'])
            revenue = product['price_usd']
        elif rand < purchase_prob + 0.05:
            interaction = 'view'
            reward = calculate_reward(interaction)
            revenue = 0.0
        elif rand < purchase_prob + 0.10:
            interaction = 'click'
            reward = calculate_reward(interaction)
            revenue = 0.0
        elif rand < 0.95:
            interaction = 'ignore'
            reward = calculate_reward(interaction)
            revenue = 0.0
        else:
            interaction = 'dismiss'
            reward = calculate_reward(interaction)
            revenue = 0.0
        
        return interaction, reward, revenue


def train_and_evaluate_linucb(
    alpha: float,
    env: SimulatedEnvironment,
    n_iterations: int = 500,
    db_path: str = 'data/recommender.db'
) -> Dict[str, Any]:
    """
    Train and evaluate LinUCB with given hyperparameters.
    
    Parameters:
    -----------
    alpha : float
        Exploration parameter
    env : SimulatedEnvironment
        Training environment
    n_iterations : int
        Number of training iterations
    db_path : str
        Database path
        
    Returns:
    --------
    dict
        Training metrics
    """
    logger.info(f"Training LinUCB with alpha={alpha}")
    
    # Create model
    model = LinUCBRecommender(
        n_features=10,
        n_products=84,
        alpha=alpha,
        db_path=db_path
    )
    
    metrics = {
        'alpha': alpha,
        'total_reward': 0.0,
        'total_revenue': 0.0,
        'purchases': 0,
        'iterations': n_iterations
    }
    
    for i in range(n_iterations):
        # Sample subscriber
        subscriber_id = np.random.choice(env.subscribers['subscriber_id'])
        state = env.get_state(subscriber_id)
        
        # Get recommendations
        recommendations = model.recommend(state, top_k=3)
        product_id = recommendations[0][0]
        
        # Simulate interaction
        interaction, reward, revenue = env.simulate_interaction(subscriber_id, product_id)
        
        # Update model
        model.update(state, product_id, reward)
        
        # Update metrics
        metrics['total_reward'] += reward
        metrics['total_revenue'] += revenue
        if interaction == 'purchase':
            metrics['purchases'] += 1
    
    metrics['avg_reward'] = metrics['total_reward'] / n_iterations
    metrics['avg_revenue'] = metrics['total_revenue'] / n_iterations
    metrics['conversion_rate'] = metrics['purchases'] / n_iterations
    
    logger.info(f"  Avg Reward: {metrics['avg_reward']:.4f}")
    logger.info(f"  Conversion: {metrics['conversion_rate']:.2%}")
    logger.info(f"  Total Revenue: ${metrics['total_revenue']:.2f}")
    
    return metrics


def train_and_evaluate_dqn(
    learning_rate: float,
    batch_size: int,
    epsilon_decay: float,
    env: SimulatedEnvironment,
    n_episodes: int = 50,
    episode_length: int = 20,
    db_path: str = 'data/recommender.db'
) -> Dict[str, Any]:
    """
    Train and evaluate DQN with given hyperparameters.
    
    Parameters:
    -----------
    learning_rate : float
        Learning rate for optimizer
    batch_size : int
        Batch size for training
    epsilon_decay : float
        Epsilon decay rate
    env : SimulatedEnvironment
        Training environment
    n_episodes : int
        Number of training episodes
    episode_length : int
        Length of each episode
    db_path : str
        Database path
        
    Returns:
    --------
    dict
        Training metrics
    """
    logger.info(f"Training DQN with lr={learning_rate}, batch_size={batch_size}, epsilon_decay={epsilon_decay}")
    
    # Create model
    model = DQNRecommender(
        state_dim=10,
        n_products=84,
        db_path=db_path,
        learning_rate=learning_rate,
        batch_size=batch_size,
        epsilon_decay=epsilon_decay
    )
    
    metrics = {
        'learning_rate': learning_rate,
        'batch_size': batch_size,
        'epsilon_decay': epsilon_decay,
        'total_reward': 0.0,
        'total_revenue': 0.0,
        'purchases': 0,
        'episodes': n_episodes
    }
    
    total_steps = 0
    
    for episode in range(n_episodes):
        episode_reward = 0.0
        
        for step in range(episode_length):
            # Sample subscriber
            subscriber_id = np.random.choice(env.subscribers['subscriber_id'])
            state = env.get_state(subscriber_id)
            
            # Get recommendations
            recommendations = model.recommend(state, top_k=3)
            product_id = recommendations[0][0]
            
            # Simulate interaction
            interaction, reward, revenue = env.simulate_interaction(subscriber_id, product_id)
            
            # Next state (for DQN training)
            next_subscriber_id = np.random.choice(env.subscribers['subscriber_id'])
            next_state = env.get_state(next_subscriber_id)
            
            # Update model
            done = (step == episode_length - 1)
            model.update(state, product_id, reward, next_state, done)
            
            # Update metrics
            episode_reward += reward
            metrics['total_revenue'] += revenue
            if interaction == 'purchase':
                metrics['purchases'] += 1
            
            total_steps += 1
        
        metrics['total_reward'] += episode_reward
    
    metrics['avg_reward'] = metrics['total_reward'] / (n_episodes * episode_length)
    metrics['avg_revenue'] = metrics['total_revenue'] / (n_episodes * episode_length)
    metrics['conversion_rate'] = metrics['purchases'] / (n_episodes * episode_length)
    
    logger.info(f"  Avg Reward: {metrics['avg_reward']:.4f}")
    logger.info(f"  Conversion: {metrics['conversion_rate']:.2%}")
    logger.info(f"  Total Revenue: ${metrics['total_revenue']:.2f}")
    
    return metrics


def tune_linucb_alpha(
    alpha_values: List[float],
    n_iterations: int = 500,
    db_path: str = 'data/recommender.db'
) -> Dict[str, Any]:
    """
    Tune LinUCB alpha parameter.
    
    Parameters:
    -----------
    alpha_values : List[float]
        Alpha values to test
    n_iterations : int
        Training iterations per configuration
    db_path : str
        Database path
        
    Returns:
    --------
    dict
        Tuning results
    """
    logger.info("=" * 60)
    logger.info("LinUCB Alpha Tuning")
    logger.info("=" * 60)
    logger.info(f"Testing alpha values: {alpha_values}")
    
    env = SimulatedEnvironment(db_path)
    
    results = []
    for alpha in alpha_values:
        metrics = train_and_evaluate_linucb(
            alpha=alpha,
            env=env,
            n_iterations=n_iterations,
            db_path=db_path
        )
        results.append(metrics)
    
    # Find best configuration
    best_result = max(results, key=lambda x: x['avg_reward'])
    
    tuning_report = {
        'model': 'LinUCB',
        'parameter': 'alpha',
        'timestamp': datetime.now().isoformat(),
        'n_iterations': n_iterations,
        'results': results,
        'best_config': {
            'alpha': best_result['alpha'],
            'avg_reward': best_result['avg_reward'],
            'conversion_rate': best_result['conversion_rate']
        }
    }
    
    logger.info("\n" + "=" * 60)
    logger.info("BEST CONFIGURATION")
    logger.info("=" * 60)
    logger.info(f"Alpha: {best_result['alpha']}")
    logger.info(f"Avg Reward: {best_result['avg_reward']:.4f}")
    logger.info(f"Conversion Rate: {best_result['conversion_rate']:.2%}")
    
    return tuning_report


def tune_dqn_lr(
    lr_values: List[float],
    n_episodes: int = 50,
    db_path: str = 'data/recommender.db'
) -> Dict[str, Any]:
    """
    Tune DQN learning rate.
    
    Parameters:
    -----------
    lr_values : List[float]
        Learning rate values to test
    n_episodes : int
        Training episodes per configuration
    db_path : str
        Database path
        
    Returns:
    --------
    dict
        Tuning results
    """
    logger.info("=" * 60)
    logger.info("DQN Learning Rate Tuning")
    logger.info("=" * 60)
    logger.info(f"Testing learning rates: {lr_values}")
    
    env = SimulatedEnvironment(db_path)
    
    results = []
    for lr in lr_values:
        metrics = train_and_evaluate_dqn(
            learning_rate=lr,
            batch_size=32,  # Default
            epsilon_decay=0.995,  # Default
            env=env,
            n_episodes=n_episodes,
            db_path=db_path
        )
        results.append(metrics)
    
    # Find best configuration
    best_result = max(results, key=lambda x: x['avg_reward'])
    
    tuning_report = {
        'model': 'DQN',
        'parameter': 'learning_rate',
        'timestamp': datetime.now().isoformat(),
        'n_episodes': n_episodes,
        'results': results,
        'best_config': {
            'learning_rate': best_result['learning_rate'],
            'avg_reward': best_result['avg_reward'],
            'conversion_rate': best_result['conversion_rate']
        }
    }
    
    logger.info("\n" + "=" * 60)
    logger.info("BEST CONFIGURATION")
    logger.info("=" * 60)
    logger.info(f"Learning Rate: {best_result['learning_rate']}")
    logger.info(f"Avg Reward: {best_result['avg_reward']:.4f}")
    logger.info(f"Conversion Rate: {best_result['conversion_rate']:.2%}")
    
    return tuning_report


def tune_dqn_batch_size(
    batch_sizes: List[int],
    n_episodes: int = 50,
    db_path: str = 'data/recommender.db'
) -> Dict[str, Any]:
    """
    Tune DQN batch size.
    
    Parameters:
    -----------
    batch_sizes : List[int]
        Batch size values to test
    n_episodes : int
        Training episodes per configuration
    db_path : str
        Database path
        
    Returns:
    --------
    dict
        Tuning results
    """
    logger.info("=" * 60)
    logger.info("DQN Batch Size Tuning")
    logger.info("=" * 60)
    logger.info(f"Testing batch sizes: {batch_sizes}")
    
    env = SimulatedEnvironment(db_path)
    
    results = []
    for batch_size in batch_sizes:
        metrics = train_and_evaluate_dqn(
            learning_rate=0.001,  # Default
            batch_size=batch_size,
            epsilon_decay=0.995,  # Default
            env=env,
            n_episodes=n_episodes,
            db_path=db_path
        )
        results.append(metrics)
    
    # Find best configuration
    best_result = max(results, key=lambda x: x['avg_reward'])
    
    tuning_report = {
        'model': 'DQN',
        'parameter': 'batch_size',
        'timestamp': datetime.now().isoformat(),
        'n_episodes': n_episodes,
        'results': results,
        'best_config': {
            'batch_size': best_result['batch_size'],
            'avg_reward': best_result['avg_reward'],
            'conversion_rate': best_result['conversion_rate']
        }
    }
    
    logger.info("\n" + "=" * 60)
    logger.info("BEST CONFIGURATION")
    logger.info("=" * 60)
    logger.info(f"Batch Size: {best_result['batch_size']}")
    logger.info(f"Avg Reward: {best_result['avg_reward']:.4f}")
    logger.info(f"Conversion Rate: {best_result['conversion_rate']:.2%}")
    
    return tuning_report


def save_tuning_report(report: Dict[str, Any], output_dir: str = 'data'):
    """Save tuning report to file."""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    # Save JSON report
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model = report['model'].lower()
    param = report['parameter']
    
    report_file = output_path / f'tuning_{model}_{param}_{timestamp}.json'
    with open(report_file, 'w') as f:
        json.dump(report, f, indent=2)
    
    logger.info(f"📊 Tuning report saved to {report_file}")
    
    # Generate markdown summary
    md_file = output_path / f'tuning_{model}_{param}.md'
    with open(md_file, 'w') as f:
        f.write(f"# {report['model']} {report['parameter'].replace('_', ' ').title()} Tuning\n\n")
        f.write(f"**Date:** {report['timestamp']}\n\n")
        
        if 'n_iterations' in report:
            f.write(f"**Iterations per config:** {report['n_iterations']}\n\n")
        elif 'n_episodes' in report:
            f.write(f"**Episodes per config:** {report['n_episodes']}\n\n")
        
        f.write("## Best Configuration\n\n")
        for key, value in report['best_config'].items():
            if isinstance(value, float):
                f.write(f"- **{key.replace('_', ' ').title()}:** {value:.6f}\n")
            else:
                f.write(f"- **{key.replace('_', ' ').title()}:** {value}\n")
        
        f.write("\n## All Results\n\n")
        f.write("| " + report['parameter'].replace('_', ' ').title() + " | Avg Reward | Conversion Rate | Total Revenue |\n")
        f.write("|" + "-" * 20 + "|" + "-" * 12 + "|" + "-" * 17 + "|" + "-" * 15 + "|\n")
        
        for result in report['results']:
            param_val = result[report['parameter']]
            f.write(f"| {param_val} | {result['avg_reward']:.4f} | {result['conversion_rate']:.2%} | ${result['total_revenue']:.2f} |\n")
    
    logger.info(f"📄 Markdown summary saved to {md_file}")
    
    return report_file, md_file


def main():
    parser = argparse.ArgumentParser(description='Tune recommender hyperparameters')
    
    parser.add_argument(
        '--model',
        type=str,
        choices=['linucb', 'dqn'],
        required=True,
        help='Model to tune'
    )
    
    parser.add_argument(
        '--param',
        type=str,
        choices=['alpha', 'lr', 'learning_rate', 'batch_size'],
        required=True,
        help='Parameter to tune'
    )
    
    parser.add_argument(
        '--range',
        type=str,
        help='Range as min,max,step (e.g., 0.1,1.0,0.1) or min,max,log for log scale'
    )
    
    parser.add_argument(
        '--values',
        type=str,
        help='Specific values to test (e.g., 16,32,64,128)'
    )
    
    parser.add_argument(
        '--iterations',
        type=int,
        default=500,
        help='Training iterations for LinUCB (default: 500)'
    )
    
    parser.add_argument(
        '--episodes',
        type=int,
        default=50,
        help='Training episodes for DQN (default: 50)'
    )
    
    parser.add_argument(
        '--db-path',
        type=str,
        default='data/recommender.db',
        help='Path to database'
    )
    
    args = parser.parse_args()
    
    try:
        # Parse parameter values
        if args.values:
            # Specific values provided
            values = [float(v) if '.' in v else int(v) for v in args.values.split(',')]
        elif args.range:
            # Range provided
            parts = args.range.split(',')
            if len(parts) == 3:
                if parts[2].lower() == 'log':
                    # Log scale
                    min_val, max_val = float(parts[0]), float(parts[1])
                    values = np.logspace(np.log10(min_val), np.log10(max_val), num=5).tolist()
                else:
                    # Linear scale
                    min_val, max_val, step = float(parts[0]), float(parts[1]), float(parts[2])
                    values = np.arange(min_val, max_val + step/2, step).tolist()
            else:
                raise ValueError("Range must be min,max,step or min,max,log")
        else:
            raise ValueError("Must provide --range or --values")
        
        # Run tuning
        if args.model == 'linucb':
            if args.param != 'alpha':
                raise ValueError("LinUCB only supports tuning 'alpha'")
            
            report = tune_linucb_alpha(
                alpha_values=values,
                n_iterations=args.iterations,
                db_path=args.db_path
            )
        
        elif args.model == 'dqn':
            if args.param in ['lr', 'learning_rate']:
                report = tune_dqn_lr(
                    lr_values=values,
                    n_episodes=args.episodes,
                    db_path=args.db_path
                )
            elif args.param == 'batch_size':
                report = tune_dqn_batch_size(
                    batch_sizes=[int(v) for v in values],
                    n_episodes=args.episodes,
                    db_path=args.db_path
                )
            else:
                raise ValueError("DQN supports tuning 'lr' or 'batch_size'")
        
        # Save report
        report_file, md_file = save_tuning_report(report)
        
        logger.info(f"\n✅ Tuning complete. Reports saved:")
        logger.info(f"  - {report_file}")
        logger.info(f"  - {md_file}")
    
    except Exception as e:
        logger.error(f"Tuning failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
