"""
LinUCB (Linear Upper Confidence Bound) Recommender for Cross-Sell/Upsell

This implementation uses contextual multi-armed bandits to recommend products
to subscribers based on their recharge history and product features.

Algorithm:
- For each product (arm), maintain:
  - A: Covariance matrix (d x d)
  - b: Reward accumulator vector (d)
- Recommendation score = θᵀx + α√(xᵀA⁻¹x)
  where θ = A⁻¹b (parameter estimate)
  and α is the exploration parameter
"""

import numpy as np
import sqlite3
import pickle
from datetime import datetime
from typing import List, Tuple, Optional, Dict, Any


class LinUCBRecommender:
    """
    Linear Upper Confidence Bound (LinUCB) Recommender System.
    
    This algorithm balances exploration and exploitation using confidence bounds.
    It learns which products to recommend based on user context features.
    
    Parameters:
    -----------
    n_features : int
        Dimension of the context feature vector
    n_products : int
        Number of products (actions/arms)
    alpha : float, default=0.5
        Exploration parameter. Higher values encourage more exploration.
    db_path : str, default='data/recommender.db'
        Path to SQLite database for logging and checkpoints
    """
    
    def __init__(
        self, 
        n_features: int, 
        n_products: int, 
        alpha: float = 0.5, 
        db_path: str = 'data/recommender.db'
    ):
        self.alpha = alpha
        self.n_features = n_features
        self.n_products = n_products
        self.db_path = db_path
        
        # Initialize parameters for each product
        # A: Covariance matrix (d x d) for each arm
        self.A = [np.identity(n_features) for _ in range(n_products)]
        # b: Reward accumulator vector (d) for each arm
        self.b = [np.zeros(n_features) for _ in range(n_products)]
        
        # Track statistics
        self.total_recommendations = 0
        self.total_updates = 0
        
    def recommend(
        self, 
        context: np.ndarray, 
        top_k: int = 3, 
        subscriber_id: Optional[int] = None,
        available_products: Optional[List[int]] = None
    ) -> List[Tuple[int, float]]:
        """
        Recommend top-k products based on LinUCB algorithm.
        
        Parameters:
        -----------
        context : np.ndarray
            Feature vector representing user/context (shape: n_features)
        top_k : int, default=3
            Number of recommendations to return
        subscriber_id : int, optional
            Subscriber ID for logging recommendations
        available_products : list of int, optional
            List of product IDs to consider (for business rule filtering)
            
        Returns:
        --------
        list of tuples
            List of (product_id, ucb_score) sorted by score descending
        """
        # Validate context shape
        if context.shape[0] != self.n_features:
            raise ValueError(
                f"Context dimension mismatch. Expected {self.n_features}, got {context.shape[0]}"
            )
        
        # Determine which products to score
        products_to_score = (
            available_products if available_products is not None 
            else range(self.n_products)
        )
        
        scores = []
        for product_id in products_to_score:
            # Calculate θ = A⁻¹b (parameter estimate)
            theta = np.linalg.solve(self.A[product_id], self.b[product_id])
            
            # Calculate confidence bound: √(xᵀA⁻¹x)
            A_inv = np.linalg.inv(self.A[product_id])
            confidence_bound = np.sqrt(context.T @ A_inv @ context)
            
            # UCB score = expected reward + exploration bonus
            ucb_score = theta.T @ context + self.alpha * confidence_bound
            
            scores.append((product_id, float(ucb_score)))
        
        # Sort by score and take top-k
        top_recommendations = sorted(scores, key=lambda x: x[1], reverse=True)[:top_k]
        
        # Log recommendations to database
        if subscriber_id is not None:
            self._log_recommendations(subscriber_id, top_recommendations)
        
        self.total_recommendations += 1
        
        return top_recommendations
    
    def update(self, context: np.ndarray, product_id: int, reward: float):
        """
        Update model parameters based on observed reward.
        
        This is the online learning step that happens after each interaction.
        
        Parameters:
        -----------
        context : np.ndarray
            Feature vector that was used for recommendation
        product_id : int
            ID of the product that was shown/purchased
        reward : float
            Observed reward (e.g., 1.0 for purchase, 0.1 for view, 0.0 for ignore)
        """
        # Validate inputs
        if context.shape[0] != self.n_features:
            raise ValueError(
                f"Context dimension mismatch. Expected {self.n_features}, got {context.shape[0]}"
            )
        if not (0 <= product_id < self.n_products):
            raise ValueError(
                f"Invalid product_id {product_id}. Must be in range [0, {self.n_products})"
            )
        
        # Update covariance matrix: A = A + xxᵀ
        self.A[product_id] += np.outer(context, context)
        
        # Update reward accumulator: b = b + r*x
        self.b[product_id] += reward * context
        
        self.total_updates += 1
    
    def save_checkpoint(self, version: int) -> None:
        """
        Save model parameters to SQLite database.
        
        Parameters:
        -----------
        version : int
            Version number for this checkpoint
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Serialize parameters
            params = {
                'A': self.A,
                'b': self.b,
                'alpha': self.alpha,
                'n_features': self.n_features,
                'n_products': self.n_products,
                'total_recommendations': self.total_recommendations,
                'total_updates': self.total_updates
            }
            params_blob = pickle.dumps(params)
            
            # Insert checkpoint
            cursor.execute('''
                INSERT INTO model_checkpoints 
                (algorithm, version, parameters, created_at)
                VALUES (?, ?, ?, ?)
            ''', ('LinUCB', version, params_blob, datetime.now().isoformat()))
            
            conn.commit()
            conn.close()
            
            print(f"✅ Checkpoint v{version} saved successfully")
            
        except sqlite3.Error as e:
            print(f"❌ Error saving checkpoint: {e}")
            raise
    
    @classmethod
    def load_checkpoint(cls, version: int, db_path: str = 'data/recommender.db') -> 'LinUCBRecommender':
        """
        Load model parameters from SQLite database.
        
        Parameters:
        -----------
        version : int
            Version number to load
        db_path : str
            Path to database
            
        Returns:
        --------
        LinUCBRecommender
            Initialized recommender with loaded parameters
        """
        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT parameters FROM model_checkpoints
                WHERE algorithm = ? AND version = ?
                ORDER BY created_at DESC
                LIMIT 1
            ''', ('LinUCB', version))
            
            result = cursor.fetchone()
            conn.close()
            
            if result is None:
                raise ValueError(f"No checkpoint found for LinUCB version {version}")
            
            # Deserialize parameters
            params = pickle.loads(result[0])
            
            # Create instance
            recommender = cls(
                n_features=params['n_features'],
                n_products=params['n_products'],
                alpha=params['alpha'],
                db_path=db_path
            )
            
            # Load state
            recommender.A = params['A']
            recommender.b = params['b']
            recommender.total_recommendations = params.get('total_recommendations', 0)
            recommender.total_updates = params.get('total_updates', 0)
            
            print(f"✅ Checkpoint v{version} loaded successfully")
            
            return recommender
            
        except sqlite3.Error as e:
            print(f"❌ Error loading checkpoint: {e}")
            raise
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get current model statistics.
        
        Returns:
        --------
        dict
            Statistics including total recommendations, updates, etc.
        """
        return {
            'algorithm': 'LinUCB',
            'n_features': self.n_features,
            'n_products': self.n_products,
            'alpha': self.alpha,
            'total_recommendations': self.total_recommendations,
            'total_updates': self.total_updates,
            'avg_updates_per_product': self.total_updates / self.n_products if self.n_products > 0 else 0
        }
    
    def get_product_statistics(self, product_id: int) -> Dict[str, Any]:
        """
        Get statistics for a specific product.
        
        Parameters:
        -----------
        product_id : int
            ID of the product
            
        Returns:
        --------
        dict
            Product-specific statistics
        """
        if not (0 <= product_id < self.n_products):
            raise ValueError(f"Invalid product_id {product_id}")
        
        theta = np.linalg.solve(self.A[product_id], self.b[product_id])
        
        return {
            'product_id': product_id,
            'theta_norm': float(np.linalg.norm(theta)),
            'A_determinant': float(np.linalg.det(self.A[product_id])),
            'b_norm': float(np.linalg.norm(self.b[product_id])),
            'estimated_reward': float(np.mean(theta))
        }
    
    def _log_recommendations(
        self, 
        subscriber_id: int, 
        recommendations: List[Tuple[int, float]]
    ) -> None:
        """
        Log recommendations to database.
        
        Parameters:
        -----------
        subscriber_id : int
            Subscriber who received recommendations
        recommendations : list of tuples
            List of (product_id, score) tuples
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            timestamp = datetime.now().isoformat()
            
            for rank, (product_id, score) in enumerate(recommendations, 1):
                cursor.execute('''
                    INSERT INTO recommendations 
                    (subscriber_id, product_id, algorithm, score, rank, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                ''', (subscriber_id, product_id, 'LinUCB', float(score), rank, timestamp))
            
            conn.commit()
            conn.close()
            
        except sqlite3.Error as e:
            # Log error but don't fail the recommendation
            print(f"⚠️  Warning: Could not log recommendations: {e}")


def calculate_reward(interaction: str, purchase_amount: float = 0.0) -> float:
    """
    Calculate reward based on user interaction.
    
    Parameters:
    -----------
    interaction : str
        Type of interaction ('purchase', 'view', 'click', 'ignore', 'dismiss')
    purchase_amount : float
        Amount of purchase (for bonus rewards)
        
    Returns:
    --------
    float
        Calculated reward
    """
    if interaction == 'purchase':
        base_reward = 1.0
        # Bonus for higher value purchases (>= $5)
        if purchase_amount >= 5.0:
            return base_reward + 0.5
        return base_reward
    elif interaction == 'view_details' or interaction == 'view':
        return 0.1  # Partial reward (interested)
    elif interaction == 'click':
        return 0.05
    elif interaction == 'ignore':
        return 0.0  # No penalty for now
    elif interaction == 'dismiss':
        return -0.1  # Slight penalty
    else:
        return 0.0
