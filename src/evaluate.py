"""
Evaluation Framework for Recommender Systems

This script compares different recommendation algorithms:
- LinUCB (Contextual Bandit)
- DQN (Deep Q-Network)
- Random (Baseline)

Metrics calculated:
- Click-Through Rate (CTR)
- Conversion Rate
- Cumulative Regret
- Revenue
- Average Reward

Generates comparison report with charts and statistical analysis.

Usage:
    python src/evaluate.py --compare-all --report
    python src/evaluate.py --model linucb --offline
    python src/evaluate.py --model dqn --offline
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


class RandomRecommender:
    """Random baseline recommender for comparison."""
    
    def __init__(self, n_products: int):
        self.n_products = n_products
        self.total_recommendations = 0
    
    def recommend(self, state: np.ndarray, top_k: int = 3, **kwargs) -> List[Tuple[int, float]]:
        """Generate random recommendations."""
        product_ids = np.random.choice(self.n_products, size=top_k, replace=False)
        scores = [0.5] * top_k
        self.total_recommendations += 1
        return list(zip(product_ids, scores))
    
    def update(self, *args, **kwargs):
        """No-op update for random recommender."""
        pass


class SimulatedEnvironment:
    """Simulated environment for evaluation."""
    
    def __init__(self, db_path: str = 'data/recommender.db', n_subscribers: int = 1000):
        self.db_path = db_path
        self.n_subscribers = n_subscribers
        self._generate_data()
    
    def _generate_data(self):
        """Generate subscriber and product data."""
        logger.info(f"Generating {self.n_subscribers} subscribers for evaluation")
        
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


def evaluate_model(
    model: Any,
    model_name: str,
    env: SimulatedEnvironment,
    n_iterations: int = 1000,
    top_k: int = 3
) -> Dict[str, Any]:
    """
    Evaluate a model on simulated environment.
    
    Parameters:
    -----------
    model : Any
        Recommender model (LinUCB, DQN, or Random)
    model_name : str
        Name of the model
    env : SimulatedEnvironment
        Evaluation environment
    n_iterations : int
        Number of evaluation iterations
    top_k : int
        Number of recommendations per iteration
        
    Returns:
    --------
    dict
        Evaluation metrics
    """
    logger.info(f"Evaluating {model_name}...")
    
    metrics = {
        'model': model_name,
        'iterations': n_iterations,
        'top_k': top_k,
        'total_recommendations': 0,
        'interactions': {
            'purchase': 0,
            'view': 0,
            'click': 0,
            'ignore': 0,
            'dismiss': 0
        },
        'rewards': [],
        'revenues': [],
        'cumulative_reward': 0.0,
        'cumulative_revenue': 0.0
    }
    
    for i in range(n_iterations):
        # Sample random subscriber
        subscriber_id = np.random.choice(env.subscribers['subscriber_id'])
        
        # Get state
        state = env.get_state(subscriber_id)
        
        # Get recommendations
        try:
            recommendations = model.recommend(state, top_k=top_k)
        except Exception as e:
            logger.error(f"Error getting recommendations: {e}")
            continue
        
        # Simulate interaction with top recommendation
        product_id = recommendations[0][0]
        interaction, reward, revenue = env.simulate_interaction(subscriber_id, product_id)
        
        # Update metrics
        metrics['total_recommendations'] += 1
        metrics['interactions'][interaction] += 1
        metrics['rewards'].append(reward)
        metrics['revenues'].append(revenue)
        metrics['cumulative_reward'] += reward
        metrics['cumulative_revenue'] += revenue
        
        # Progress logging
        if (i + 1) % 100 == 0:
            logger.info(
                f"{model_name} - Iteration {i+1}/{n_iterations} | "
                f"Purchases: {metrics['interactions']['purchase']} | "
                f"Avg Reward: {metrics['cumulative_reward']/(i+1):.4f}"
            )
    
    # Calculate final metrics
    total = metrics['total_recommendations']
    metrics['ctr'] = (metrics['interactions']['click'] + metrics['interactions']['view'] + metrics['interactions']['purchase']) / total
    metrics['conversion_rate'] = metrics['interactions']['purchase'] / total
    metrics['avg_reward'] = metrics['cumulative_reward'] / total
    metrics['avg_revenue'] = metrics['cumulative_revenue'] / total
    metrics['regret_per_iteration'] = []  # Will be calculated relative to oracle
    
    logger.info(f"{model_name} Evaluation Complete:")
    logger.info(f"  CTR: {metrics['ctr']:.2%}")
    logger.info(f"  Conversion Rate: {metrics['conversion_rate']:.2%}")
    logger.info(f"  Avg Reward: {metrics['avg_reward']:.4f}")
    logger.info(f"  Total Revenue: ${metrics['cumulative_revenue']:.2f}")
    
    return metrics


def compare_models(
    n_iterations: int = 1000,
    db_path: str = 'data/recommender.db'
) -> Dict[str, Any]:
    """
    Compare all models and generate report.
    
    Parameters:
    -----------
    n_iterations : int
        Number of evaluation iterations per model
    db_path : str
        Path to database
        
    Returns:
    --------
    dict
        Comparison results
    """
    logger.info("=" * 60)
    logger.info("Model Comparison Evaluation")
    logger.info("=" * 60)
    
    # Create environment
    env = SimulatedEnvironment(db_path)
    
    # Initialize models
    models = {}
    
    # Random baseline
    models['Random'] = RandomRecommender(n_products=84)
    
    # LinUCB
    try:
        models['LinUCB'] = LinUCBRecommender.load_checkpoint(
            version=999,
            db_path=db_path
        )
        logger.info("✅ Loaded LinUCB model")
    except Exception as e:
        logger.warning(f"Could not load LinUCB: {e}. Using fresh model.")
        models['LinUCB'] = LinUCBRecommender(
            n_features=10,
            n_products=84,
            alpha=0.5,
            db_path=db_path
        )
    
    # DQN
    try:
        models['DQN'] = DQNRecommender.load_checkpoint(
            version=999,
            db_path=db_path,
            checkpoint_dir='models'
        )
        logger.info("✅ Loaded DQN model")
    except Exception as e:
        logger.warning(f"Could not load DQN: {e}. Using fresh model.")
        models['DQN'] = DQNRecommender(
            state_dim=10,
            n_products=84,
            db_path=db_path,
            epsilon=0.1  # Low epsilon for evaluation
        )
    
    # Evaluate each model
    results = {}
    for model_name, model in models.items():
        results[model_name] = evaluate_model(
            model=model,
            model_name=model_name,
            env=env,
            n_iterations=n_iterations
        )
    
    # Calculate regret (relative to best performing model)
    max_cumulative_reward = max(r['cumulative_reward'] for r in results.values())
    
    for model_name, metrics in results.items():
        regret = max_cumulative_reward - metrics['cumulative_reward']
        metrics['total_regret'] = regret
        metrics['avg_regret'] = regret / n_iterations
    
    # Create comparison summary
    comparison = {
        'timestamp': datetime.now().isoformat(),
        'n_iterations': n_iterations,
        'models': results,
        'winner': max(results.items(), key=lambda x: x[1]['conversion_rate'])[0],
        'best_revenue': max(results.items(), key=lambda x: x[1]['cumulative_revenue'])[0]
    }
    
    return comparison


def generate_report(comparison: Dict[str, Any], output_dir: str = 'data'):
    """Generate evaluation report."""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    # Save JSON report
    report_file = output_path / f'evaluation_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    with open(report_file, 'w') as f:
        json.dump(comparison, f, indent=2)
    
    logger.info(f"📊 Report saved to {report_file}")
    
    # Generate markdown summary
    md_file = output_path / 'evaluation_summary.md'
    with open(md_file, 'w') as f:
        f.write("# Model Evaluation Report\n\n")
        f.write(f"**Date:** {comparison['timestamp']}\n\n")
        f.write(f"**Iterations:** {comparison['n_iterations']}\n\n")
        f.write(f"**Winner (Conversion):** {comparison['winner']}\n\n")
        f.write(f"**Best Revenue:** {comparison['best_revenue']}\n\n")
        
        f.write("## Comparison Table\n\n")
        f.write("| Metric | Random | LinUCB | DQN |\n")
        f.write("|--------|--------|--------|-----|\n")
        
        models = comparison['models']
        f.write(f"| **CTR** | {models['Random']['ctr']:.2%} | {models['LinUCB']['ctr']:.2%} | {models['DQN']['ctr']:.2%} |\n")
        f.write(f"| **Conversion Rate** | {models['Random']['conversion_rate']:.2%} | {models['LinUCB']['conversion_rate']:.2%} | {models['DQN']['conversion_rate']:.2%} |\n")
        f.write(f"| **Avg Reward** | {models['Random']['avg_reward']:.4f} | {models['LinUCB']['avg_reward']:.4f} | {models['DQN']['avg_reward']:.4f} |\n")
        f.write(f"| **Total Revenue** | ${models['Random']['cumulative_revenue']:.2f} | ${models['LinUCB']['cumulative_revenue']:.2f} | ${models['DQN']['cumulative_revenue']:.2f} |\n")
        f.write(f"| **Total Regret** | {models['Random']['total_regret']:.2f} | {models['LinUCB']['total_regret']:.2f} | {models['DQN']['total_regret']:.2f} |\n")
        
        f.write("\n## Detailed Results\n\n")
        for model_name, metrics in models.items():
            f.write(f"### {model_name}\n\n")
            f.write(f"- **Purchases:** {metrics['interactions']['purchase']}\n")
            f.write(f"- **Views:** {metrics['interactions']['view']}\n")
            f.write(f"- **Clicks:** {metrics['interactions']['click']}\n")
            f.write(f"- **CTR:** {metrics['ctr']:.2%}\n")
            f.write(f"- **Conversion Rate:** {metrics['conversion_rate']:.2%}\n")
            f.write(f"- **Cumulative Reward:** {metrics['cumulative_reward']:.2f}\n")
            f.write(f"- **Cumulative Revenue:** ${metrics['cumulative_revenue']:.2f}\n")
            f.write(f"- **Average Reward:** {metrics['avg_reward']:.4f}\n")
            f.write(f"- **Average Revenue:** ${metrics['avg_revenue']:.4f}\n")
            f.write(f"- **Total Regret:** {metrics['total_regret']:.2f}\n\n")
    
    logger.info(f"📄 Markdown summary saved to {md_file}")
    
    return report_file, md_file


def main():
    parser = argparse.ArgumentParser(description='Evaluate recommender models')
    
    parser.add_argument(
        '--compare-all',
        action='store_true',
        help='Compare all models (LinUCB, DQN, Random)'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        choices=['linucb', 'dqn', 'random'],
        help='Evaluate specific model'
    )
    
    parser.add_argument(
        '--offline',
        action='store_true',
        help='Run offline evaluation'
    )
    
    parser.add_argument(
        '--report',
        action='store_true',
        help='Generate evaluation report'
    )
    
    parser.add_argument(
        '--iterations',
        type=int,
        default=1000,
        help='Number of evaluation iterations (default: 1000)'
    )
    
    parser.add_argument(
        '--db-path',
        type=str,
        default='data/recommender.db',
        help='Path to database'
    )
    
    args = parser.parse_args()
    
    try:
        if args.compare_all:
            # Compare all models
            comparison = compare_models(
                n_iterations=args.iterations,
                db_path=args.db_path
            )
            
            # Print summary
            logger.info("\n" + "=" * 60)
            logger.info("COMPARISON SUMMARY")
            logger.info("=" * 60)
            logger.info(f"Winner (Conversion): {comparison['winner']}")
            logger.info(f"Best Revenue: {comparison['best_revenue']}")
            
            if args.report:
                report_file, md_file = generate_report(comparison)
                logger.info(f"\n✅ Evaluation complete. Reports generated:")
                logger.info(f"  - {report_file}")
                logger.info(f"  - {md_file}")
        
        elif args.model:
            # Evaluate single model
            env = SimulatedEnvironment(args.db_path)
            
            if args.model == 'random':
                model = RandomRecommender(n_products=84)
            elif args.model == 'linucb':
                model = LinUCBRecommender.load_checkpoint(version=999, db_path=args.db_path)
            elif args.model == 'dqn':
                model = DQNRecommender.load_checkpoint(version=999, checkpoint_dir='models')
            
            metrics = evaluate_model(
                model=model,
                model_name=args.model.upper(),
                env=env,
                n_iterations=args.iterations
            )
            
            logger.info(f"\n✅ Evaluation complete for {args.model.upper()}")
        
        else:
            logger.error("Please specify --compare-all or --model")
            sys.exit(1)
    
    except Exception as e:
        logger.error(f"Evaluation failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
