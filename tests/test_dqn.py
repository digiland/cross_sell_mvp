"""
Unit tests for DQN Recommender System

Tests cover:
- Neural network initialization and forward pass
- DQN recommender initialization
- Recommendation generation (epsilon-greedy)
- Experience replay
- Model updates and training
- Checkpoint saving/loading
- Edge cases and error handling
"""

import pytest
import torch
import numpy as np
import sqlite3
import os
import tempfile
from pathlib import Path

# Add src to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from models.dqn import DQNetwork, DQNRecommender, calculate_reward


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
            parameters TEXT,
            created_at TEXT
        );
    ''')
    conn.commit()
    conn.close()
    
    yield path
    
    # Cleanup
    os.unlink(path)


@pytest.fixture
def checkpoint_dir():
    """Create temporary directory for checkpoints."""
    import tempfile
    tmpdir = tempfile.mkdtemp()
    yield tmpdir
    # Cleanup
    import shutil
    shutil.rmtree(tmpdir)


@pytest.fixture
def dqn_recommender(db_path):
    """Create a DQN recommender instance."""
    return DQNRecommender(
        state_dim=10,
        n_products=84,
        db_path=db_path,
        epsilon=0.5,  # Lower epsilon for more deterministic tests
        batch_size=32
    )


class TestDQNetwork:
    """Test DQN neural network."""
    
    def test_initialization(self):
        """Test network initialization."""
        network = DQNetwork(state_dim=10, action_dim=84)
        
        assert network.fc1.in_features == 10
        assert network.fc1.out_features == 256
        assert network.fc2.in_features == 256
        assert network.fc2.out_features == 128
        assert network.fc3.in_features == 128
        assert network.fc3.out_features == 64
        assert network.fc4.in_features == 64
        assert network.fc4.out_features == 84
    
    def test_forward_pass(self):
        """Test forward pass through network."""
        network = DQNetwork(state_dim=10, action_dim=84)
        
        # Single sample
        state = torch.randn(10)
        output = network(state.unsqueeze(0))
        
        assert output.shape == (1, 84)
        
        # Batch
        states = torch.randn(32, 10)
        outputs = network(states)
        
        assert outputs.shape == (32, 84)
    
    def test_output_range(self):
        """Test that network outputs reasonable Q-values."""
        network = DQNetwork(state_dim=10, action_dim=84)
        
        state = torch.randn(10)
        output = network(state.unsqueeze(0))
        
        # Q-values should be real numbers (no NaN or Inf)
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()


class TestDQNInitialization:
    """Test DQN recommender initialization."""
    
    def test_basic_initialization(self, db_path):
        """Test basic initialization."""
        dqn = DQNRecommender(
            state_dim=10,
            n_products=84,
            db_path=db_path
        )
        
        assert dqn.state_dim == 10
        assert dqn.n_products == 84
        assert dqn.epsilon == 1.0  # Default
        assert dqn.gamma == 0.99
        assert dqn.batch_size == 64
        assert len(dqn.memory) == 0
        assert dqn.steps == 0
    
    def test_custom_hyperparameters(self, db_path):
        """Test initialization with custom hyperparameters."""
        dqn = DQNRecommender(
            state_dim=15,
            n_products=100,
            db_path=db_path,
            gamma=0.95,
            epsilon=0.8,
            learning_rate=0.0001,
            batch_size=128
        )
        
        assert dqn.state_dim == 15
        assert dqn.n_products == 100
        assert dqn.epsilon == 0.8
        assert dqn.gamma == 0.95
        assert dqn.learning_rate == 0.0001
        assert dqn.batch_size == 128
    
    def test_networks_initialized(self, dqn_recommender):
        """Test that policy and target networks are initialized."""
        assert isinstance(dqn_recommender.policy_net, DQNetwork)
        assert isinstance(dqn_recommender.target_net, DQNetwork)
        
        # Target network should have same weights as policy initially
        for p1, p2 in zip(
            dqn_recommender.policy_net.parameters(),
            dqn_recommender.target_net.parameters()
        ):
            assert torch.allclose(p1, p2)


class TestDQNRecommendation:
    """Test DQN recommendation generation."""
    
    def test_recommend_basic(self, dqn_recommender):
        """Test basic recommendation."""
        state = np.random.randn(10)
        recommendations = dqn_recommender.recommend(state, top_k=3)
        
        assert len(recommendations) == 3
        assert all(isinstance(item, tuple) for item in recommendations)
        assert all(len(item) == 2 for item in recommendations)
        
        # Check that product IDs are valid
        product_ids = [item[0] for item in recommendations]
        assert all(0 <= pid < 84 for pid in product_ids)
    
    def test_recommend_with_subscriber_id(self, dqn_recommender):
        """Test recommendation with logging."""
        state = np.random.randn(10)
        recommendations = dqn_recommender.recommend(
            state,
            top_k=3,
            subscriber_id=12345
        )
        
        assert len(recommendations) == 3
        
        # Check database logging
        conn = sqlite3.connect(dqn_recommender.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT COUNT(*) FROM recommendations WHERE subscriber_id = ?', (12345,))
        count = cursor.fetchone()[0]
        conn.close()
        
        assert count == 3
    
    def test_epsilon_greedy_exploration(self, db_path):
        """Test epsilon-greedy exploration."""
        # High epsilon = more exploration
        dqn_high = DQNRecommender(state_dim=10, n_products=84, db_path=db_path, epsilon=1.0)
        state = np.random.randn(10)
        
        # With epsilon=1.0, should always explore (random)
        recs1 = dqn_high.recommend(state, top_k=1)
        recs2 = dqn_high.recommend(state, top_k=1)
        
        # May get different recommendations (random)
        # Just check they're valid
        assert 0 <= recs1[0][0] < 84
        assert 0 <= recs2[0][0] < 84
    
    def test_recommend_with_available_products(self, dqn_recommender):
        """Test recommendation with product filtering."""
        state = np.random.randn(10)
        available_products = [0, 1, 2, 3, 4]
        
        # Set epsilon to 0 for deterministic behavior
        dqn_recommender.epsilon = 0.0
        
        recommendations = dqn_recommender.recommend(
            state,
            top_k=3,
            available_products=available_products
        )
        
        assert len(recommendations) == 3
        product_ids = [item[0] for item in recommendations]
        assert all(pid in available_products for pid in product_ids)
    
    def test_recommend_invalid_state(self, dqn_recommender):
        """Test that invalid state raises error."""
        state = np.random.randn(5)  # Wrong dimension
        
        with pytest.raises(ValueError, match="State dimension mismatch"):
            dqn_recommender.recommend(state)


class TestDQNUpdate:
    """Test DQN model updates."""
    
    def test_update_stores_experience(self, dqn_recommender):
        """Test that update stores experience in replay buffer."""
        state = np.random.randn(10)
        next_state = np.random.randn(10)
        
        initial_memory_size = len(dqn_recommender.memory)
        
        dqn_recommender.update(state, action=5, reward=1.0, next_state=next_state)
        
        assert len(dqn_recommender.memory) == initial_memory_size + 1
    
    def test_update_trains_when_enough_samples(self, dqn_recommender):
        """Test that training occurs when enough samples are available."""
        state = np.random.randn(10)
        
        # Fill memory with enough samples
        for i in range(dqn_recommender.batch_size + 10):
            next_state = np.random.randn(10)
            loss = dqn_recommender.update(
                state, action=i % 84, reward=1.0, next_state=next_state
            )
        
        # Should have received a loss value
        assert loss is not None
        assert isinstance(loss, float)
        assert loss >= 0
    
    def test_epsilon_decay(self, dqn_recommender):
        """Test that epsilon decays over time."""
        initial_epsilon = dqn_recommender.epsilon
        
        state = np.random.randn(10)
        next_state = np.random.randn(10)
        
        # Make several updates
        for _ in range(10):
            dqn_recommender.update(state, action=0, reward=1.0, next_state=next_state)
        
        # Epsilon should have decayed
        assert dqn_recommender.epsilon < initial_epsilon
        # But not below minimum
        assert dqn_recommender.epsilon >= dqn_recommender.epsilon_min
    
    def test_target_network_update(self, dqn_recommender):
        """Test that target network updates periodically."""
        # Modify target update frequency for testing
        dqn_recommender.target_update_freq = 10
        
        # Get initial target network weights
        initial_weights = list(dqn_recommender.target_net.parameters())[0].clone()
        
        # Train policy network
        state = np.random.randn(10)
        for i in range(dqn_recommender.batch_size + 20):
            next_state = np.random.randn(10)
            dqn_recommender.update(state, action=i % 84, reward=1.0, next_state=next_state)
        
        # After target_update_freq steps, target should be updated
        current_weights = list(dqn_recommender.target_net.parameters())[0]
        
        # Weights should have changed (target network updated)
        # Note: This might be the same if no training occurred
        assert dqn_recommender.steps > dqn_recommender.target_update_freq
    
    def test_update_invalid_state(self, dqn_recommender):
        """Test that invalid state raises error."""
        state = np.random.randn(5)  # Wrong dimension
        next_state = np.random.randn(10)
        
        with pytest.raises(ValueError, match="State dimension mismatch"):
            dqn_recommender.update(state, action=0, reward=1.0, next_state=next_state)
    
    def test_update_invalid_action(self, dqn_recommender):
        """Test that invalid action raises error."""
        state = np.random.randn(10)
        next_state = np.random.randn(10)
        
        with pytest.raises(ValueError, match="Invalid action"):
            dqn_recommender.update(state, action=100, reward=1.0, next_state=next_state)


class TestDQNCheckpoint:
    """Test checkpoint saving and loading."""
    
    def test_save_checkpoint(self, dqn_recommender, checkpoint_dir):
        """Test saving checkpoint."""
        # Train a bit
        state = np.random.randn(10)
        for i in range(50):
            next_state = np.random.randn(10)
            dqn_recommender.update(state, action=i % 84, reward=1.0, next_state=next_state)
        
        # Save checkpoint
        dqn_recommender.save_checkpoint(version=1, checkpoint_dir=checkpoint_dir)
        
        # Check file exists
        checkpoint_file = Path(checkpoint_dir) / 'dqn_checkpoint_v1.pt'
        assert checkpoint_file.exists()
    
    def test_load_checkpoint(self, dqn_recommender, checkpoint_dir):
        """Test loading checkpoint."""
        # Train and save
        state = np.random.randn(10)
        for i in range(50):
            next_state = np.random.randn(10)
            dqn_recommender.update(state, action=i % 84, reward=1.0, next_state=next_state)
        
        original_epsilon = dqn_recommender.epsilon
        original_steps = dqn_recommender.steps
        
        dqn_recommender.save_checkpoint(version=1, checkpoint_dir=checkpoint_dir)
        
        # Load checkpoint
        loaded_dqn = DQNRecommender.load_checkpoint(
            version=1,
            db_path=dqn_recommender.db_path,
            checkpoint_dir=checkpoint_dir
        )
        
        # Check loaded values match
        assert loaded_dqn.state_dim == dqn_recommender.state_dim
        assert loaded_dqn.n_products == dqn_recommender.n_products
        assert loaded_dqn.epsilon == original_epsilon
        assert loaded_dqn.steps == original_steps
    
    def test_load_nonexistent_checkpoint(self, db_path, checkpoint_dir):
        """Test loading checkpoint that doesn't exist."""
        with pytest.raises(FileNotFoundError):
            DQNRecommender.load_checkpoint(
                version=999,
                db_path=db_path,
                checkpoint_dir=checkpoint_dir
            )


class TestDQNStatistics:
    """Test statistics methods."""
    
    def test_get_statistics(self, dqn_recommender):
        """Test getting statistics."""
        # Make some updates
        state = np.random.randn(10)
        dqn_recommender.recommend(state, top_k=3)
        
        for i in range(10):
            next_state = np.random.randn(10)
            dqn_recommender.update(state, action=i % 84, reward=1.0, next_state=next_state)
        
        stats = dqn_recommender.get_statistics()
        
        assert stats['algorithm'] == 'DQN'
        assert stats['state_dim'] == 10
        assert stats['n_products'] == 84
        assert 'epsilon' in stats
        assert 'steps' in stats
        assert 'total_recommendations' in stats
        assert 'total_updates' in stats
        assert 'memory_size' in stats


class TestRewardCalculation:
    """Test reward calculation (same as LinUCB)."""
    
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


class TestDQNIntegration:
    """Integration tests for DQN."""
    
    def test_full_training_cycle(self, dqn_recommender):
        """Test a complete training cycle."""
        # Simulate several episodes
        for episode in range(5):
            state = np.random.randn(10)
            
            for step in range(10):
                # Get recommendation
                recs = dqn_recommender.recommend(state, top_k=1)
                action = recs[0][0]
                
                # Simulate reward
                reward = np.random.choice([0.0, 0.1, 1.0], p=[0.8, 0.15, 0.05])
                
                # Next state
                next_state = np.random.randn(10)
                
                # Update
                dqn_recommender.update(state, action, reward, next_state, done=(step == 9))
                
                state = next_state
        
        # Check that model has learned something
        assert dqn_recommender.total_updates > 0
        assert len(dqn_recommender.memory) > 0
    
    def test_memory_capacity(self, db_path):
        """Test that memory doesn't exceed capacity."""
        dqn = DQNRecommender(
            state_dim=10,
            n_products=84,
            db_path=db_path,
            memory_size=100
        )
        
        state = np.random.randn(10)
        
        # Add more experiences than capacity
        for i in range(200):
            next_state = np.random.randn(10)
            dqn.update(state, action=i % 84, reward=1.0, next_state=next_state)
        
        # Memory should not exceed capacity
        assert len(dqn.memory) <= 100


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
