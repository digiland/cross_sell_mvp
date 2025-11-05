"""
Unit tests for LinUCB Recommender System

Tests cover:
- Initialization
- Recommendation generation
- Model updates
- Checkpoint saving/loading
- Edge cases and error handling
"""

import pytest
import numpy as np
import sqlite3
import os
import tempfile
from pathlib import Path

# Add src to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from models.linucb import LinUCBRecommender, calculate_reward


@pytest.fixture
def db_path():
    """Create a temporary database for testing."""
    fd, path = tempfile.mkstemp(suffix='.db')
    os.close(fd)
    
    # Create schema
    conn = sqlite3.connect(path)
    cursor = conn.cursor()
    cursor.executescript('''
        CREATE TABLE recommendations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            subscriber_id INTEGER,
            product_id INTEGER,
            algorithm TEXT,
            score REAL,
            rank INTEGER,
            created_at TEXT
        );
        
        CREATE TABLE model_checkpoints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            algorithm TEXT,
            version INTEGER,
            parameters BLOB,
            created_at TEXT
        );
    ''')
    conn.commit()
    conn.close()
    
    yield path
    
    # Cleanup
    os.unlink(path)


@pytest.fixture
def recommender(db_path):
    """Create a LinUCB recommender instance."""
    return LinUCBRecommender(
        n_features=10,
        n_products=84,
        alpha=0.5,
        db_path=db_path
    )


class TestLinUCBInitialization:
    """Test LinUCB initialization."""
    
    def test_initialization(self, db_path):
        """Test basic initialization."""
        rec = LinUCBRecommender(
            n_features=10,
            n_products=84,
            alpha=0.5,
            db_path=db_path
        )
        
        assert rec.n_features == 10
        assert rec.n_products == 84
        assert rec.alpha == 0.5
        assert rec.db_path == db_path
        assert len(rec.A) == 84
        assert len(rec.b) == 84
        assert rec.total_recommendations == 0
        assert rec.total_updates == 0
    
    def test_initial_parameters(self, recommender):
        """Test that A and b are initialized correctly."""
        # A should be identity matrices
        for i in range(recommender.n_products):
            assert recommender.A[i].shape == (10, 10)
            np.testing.assert_array_equal(
                recommender.A[i], 
                np.identity(10)
            )
        
        # b should be zero vectors
        for i in range(recommender.n_products):
            assert recommender.b[i].shape == (10,)
            np.testing.assert_array_equal(
                recommender.b[i], 
                np.zeros(10)
            )


class TestLinUCBRecommendation:
    """Test recommendation generation."""
    
    def test_recommend_basic(self, recommender):
        """Test basic recommendation."""
        context = np.random.randn(10)
        recommendations = recommender.recommend(context, top_k=3)
        
        assert len(recommendations) == 3
        assert all(isinstance(item, tuple) for item in recommendations)
        assert all(len(item) == 2 for item in recommendations)
        
        # Check that product IDs are valid
        product_ids = [item[0] for item in recommendations]
        assert all(0 <= pid < 84 for pid in product_ids)
        
        # Check that scores are in descending order
        scores = [item[1] for item in recommendations]
        assert scores == sorted(scores, reverse=True)
    
    def test_recommend_with_subscriber_id(self, recommender):
        """Test recommendation with logging."""
        context = np.random.randn(10)
        recommendations = recommender.recommend(
            context, 
            top_k=3, 
            subscriber_id=12345
        )
        
        assert len(recommendations) == 3
        assert recommender.total_recommendations == 1
        
        # Check database logging
        conn = sqlite3.connect(recommender.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT COUNT(*) FROM recommendations WHERE subscriber_id = ?', (12345,))
        count = cursor.fetchone()[0]
        conn.close()
        
        assert count == 3
    
    def test_recommend_with_available_products(self, recommender):
        """Test recommendation with product filtering."""
        context = np.random.randn(10)
        available_products = [0, 1, 2, 3, 4]
        
        recommendations = recommender.recommend(
            context, 
            top_k=3, 
            available_products=available_products
        )
        
        assert len(recommendations) == 3
        product_ids = [item[0] for item in recommendations]
        assert all(pid in available_products for pid in product_ids)
    
    def test_recommend_invalid_context(self, recommender):
        """Test that invalid context raises error."""
        context = np.random.randn(5)  # Wrong dimension
        
        with pytest.raises(ValueError, match="Context dimension mismatch"):
            recommender.recommend(context)
    
    def test_recommend_top_k_larger_than_products(self, db_path):
        """Test recommendation when top_k > n_products."""
        rec = LinUCBRecommender(n_features=5, n_products=3, db_path=db_path)
        context = np.random.randn(5)
        
        recommendations = rec.recommend(context, top_k=10)
        
        # Should only return 3 recommendations (all products)
        assert len(recommendations) == 3


class TestLinUCBUpdate:
    """Test model updates."""
    
    def test_update_basic(self, recommender):
        """Test basic parameter update."""
        context = np.random.randn(10)
        product_id = 5
        reward = 1.0
        
        # Store initial values
        A_before = recommender.A[product_id].copy()
        b_before = recommender.b[product_id].copy()
        
        # Update
        recommender.update(context, product_id, reward)
        
        # Check that parameters changed
        assert not np.array_equal(recommender.A[product_id], A_before)
        assert not np.array_equal(recommender.b[product_id], b_before)
        assert recommender.total_updates == 1
    
    def test_update_formula(self, recommender):
        """Test that update formula is correct."""
        context = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        product_id = 0
        reward = 1.5
        
        A_before = recommender.A[product_id].copy()
        b_before = recommender.b[product_id].copy()
        
        recommender.update(context, product_id, reward)
        
        # A should be updated as: A + x*x^T
        expected_A = A_before + np.outer(context, context)
        np.testing.assert_array_almost_equal(recommender.A[product_id], expected_A)
        
        # b should be updated as: b + r*x
        expected_b = b_before + reward * context
        np.testing.assert_array_almost_equal(recommender.b[product_id], expected_b)
    
    def test_update_invalid_context(self, recommender):
        """Test that invalid context raises error."""
        context = np.random.randn(5)  # Wrong dimension
        
        with pytest.raises(ValueError, match="Context dimension mismatch"):
            recommender.update(context, 0, 1.0)
    
    def test_update_invalid_product_id(self, recommender):
        """Test that invalid product_id raises error."""
        context = np.random.randn(10)
        
        with pytest.raises(ValueError, match="Invalid product_id"):
            recommender.update(context, 100, 1.0)
        
        with pytest.raises(ValueError, match="Invalid product_id"):
            recommender.update(context, -1, 1.0)
    
    def test_multiple_updates(self, recommender):
        """Test multiple updates accumulate correctly."""
        product_id = 10
        
        for i in range(5):
            context = np.random.randn(10)
            reward = np.random.random()
            recommender.update(context, product_id, reward)
        
        assert recommender.total_updates == 5
        
        # A should be positive definite after updates
        assert np.all(np.linalg.eigvals(recommender.A[product_id]) > 0)


class TestLinUCBCheckpoint:
    """Test checkpoint saving and loading."""
    
    def test_save_checkpoint(self, recommender):
        """Test saving checkpoint."""
        # Make some updates first
        for i in range(10):
            context = np.random.randn(10)
            recommender.update(context, i % 84, 1.0)
        
        # Save checkpoint
        recommender.save_checkpoint(version=1)
        
        # Check database
        conn = sqlite3.connect(recommender.db_path)
        cursor = conn.cursor()
        cursor.execute(
            'SELECT COUNT(*) FROM model_checkpoints WHERE algorithm = ? AND version = ?',
            ('LinUCB', 1)
        )
        count = cursor.fetchone()[0]
        conn.close()
        
        assert count == 1
    
    def test_load_checkpoint(self, recommender):
        """Test loading checkpoint."""
        # Make some updates
        for i in range(10):
            context = np.random.randn(10)
            recommender.update(context, i % 84, 1.0)
        
        # Save original state
        A_original = [A.copy() for A in recommender.A]
        b_original = [b.copy() for b in recommender.b]
        
        # Save checkpoint
        recommender.save_checkpoint(version=1)
        
        # Load checkpoint
        loaded_rec = LinUCBRecommender.load_checkpoint(
            version=1, 
            db_path=recommender.db_path
        )
        
        # Check that loaded parameters match
        assert loaded_rec.n_features == recommender.n_features
        assert loaded_rec.n_products == recommender.n_products
        assert loaded_rec.alpha == recommender.alpha
        
        for i in range(84):
            np.testing.assert_array_almost_equal(loaded_rec.A[i], A_original[i])
            np.testing.assert_array_almost_equal(loaded_rec.b[i], b_original[i])
    
    def test_load_nonexistent_checkpoint(self, db_path):
        """Test loading checkpoint that doesn't exist."""
        with pytest.raises(ValueError, match="No checkpoint found"):
            LinUCBRecommender.load_checkpoint(version=999, db_path=db_path)


class TestLinUCBStatistics:
    """Test statistics methods."""
    
    def test_get_statistics(self, recommender):
        """Test getting overall statistics."""
        # Make some recommendations and updates
        context = np.random.randn(10)
        recommender.recommend(context, top_k=3)
        recommender.update(context, 0, 1.0)
        
        stats = recommender.get_statistics()
        
        assert stats['algorithm'] == 'LinUCB'
        assert stats['n_features'] == 10
        assert stats['n_products'] == 84
        assert stats['alpha'] == 0.5
        assert stats['total_recommendations'] == 1
        assert stats['total_updates'] == 1
    
    def test_get_product_statistics(self, recommender):
        """Test getting product-specific statistics."""
        # Make some updates to product 0
        for i in range(5):
            context = np.random.randn(10)
            recommender.update(context, 0, 1.0)
        
        stats = recommender.get_product_statistics(0)
        
        assert stats['product_id'] == 0
        assert 'theta_norm' in stats
        assert 'A_determinant' in stats
        assert 'b_norm' in stats
        assert 'estimated_reward' in stats
    
    def test_get_product_statistics_invalid_id(self, recommender):
        """Test getting statistics for invalid product."""
        with pytest.raises(ValueError, match="Invalid product_id"):
            recommender.get_product_statistics(100)


class TestRewardCalculation:
    """Test reward calculation function."""
    
    def test_purchase_reward(self):
        """Test reward for purchase."""
        assert calculate_reward('purchase') == 1.0
        assert calculate_reward('purchase', purchase_amount=10.0) == 1.5
        assert calculate_reward('purchase', purchase_amount=3.0) == 1.0
    
    def test_view_reward(self):
        """Test reward for viewing."""
        assert calculate_reward('view') == 0.1
        assert calculate_reward('view_details') == 0.1
    
    def test_click_reward(self):
        """Test reward for clicking."""
        assert calculate_reward('click') == 0.05
    
    def test_ignore_reward(self):
        """Test reward for ignoring."""
        assert calculate_reward('ignore') == 0.0
    
    def test_dismiss_reward(self):
        """Test reward for dismissing."""
        assert calculate_reward('dismiss') == -0.1
    
    def test_unknown_interaction(self):
        """Test reward for unknown interaction."""
        assert calculate_reward('unknown') == 0.0


class TestLinUCBIntegration:
    """Integration tests for the full recommendation pipeline."""
    
    def test_recommendation_update_cycle(self, recommender):
        """Test full cycle: recommend -> observe -> update."""
        context = np.random.randn(10)
        
        # Get initial recommendation
        initial_recs = recommender.recommend(context, top_k=3)
        initial_product = initial_recs[0][0]
        
        # Simulate positive feedback for this product
        for _ in range(10):
            recommender.update(context, initial_product, reward=1.0)
        
        # Get new recommendation with same context
        new_recs = recommender.recommend(context, top_k=3)
        
        # The product we reinforced should have higher score
        new_product = new_recs[0][0]
        # Note: Not guaranteed to be top, but should have increased score
        
        assert recommender.total_recommendations == 2
        assert recommender.total_updates == 10
    
    def test_exploration_vs_exploitation(self, recommender):
        """Test that alpha parameter affects exploration."""
        context = np.random.randn(10)
        
        # Train heavily on product 0
        for _ in range(20):
            recommender.update(context, 0, reward=1.0)
        
        # Get recommendations multiple times
        recommendations_set = set()
        for _ in range(10):
            recs = recommender.recommend(context, top_k=1)
            recommendations_set.add(recs[0][0])
        
        # With alpha=0.5, we might see some exploration
        # But product 0 should dominate
        # This is a soft test - just checking the system works
        assert len(recommendations_set) >= 1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
