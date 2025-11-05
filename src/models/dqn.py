"""
Deep Q-Network (DQN) Recommender for Cross-Sell/Upsell

This implementation uses deep reinforcement learning to recommend products
to subscribers based on their context and learns long-term value through
Q-learning with experience replay and target networks.

Algorithm:
- Policy Network: Estimates Q-values for each product (action)
- Target Network: Stabilizes training with periodic updates
- Experience Replay: Learns from past experiences
- Epsilon-Greedy: Balances exploration and exploitation
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DQNetwork(nn.Module):
    """
    Deep Q-Network architecture.
    
    A fully connected neural network that takes state features as input
    and outputs Q-values for each possible action (product recommendation).
    
    Architecture:
    - Input: state_dim features
    - Hidden: 256 -> 128 -> 64 neurons
    - Output: action_dim Q-values
    """
    
    def __init__(self, state_dim: int, action_dim: int):
        """
        Initialize DQN.
        
        Parameters:
        -----------
        state_dim : int
            Dimension of state feature vector
        action_dim : int
            Number of possible actions (products)
        """
        super(DQNetwork, self).__init__()
        
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, action_dim)
        
        # Initialize weights using He initialization
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Parameters:
        -----------
        x : torch.Tensor
            State features (batch_size, state_dim)
            
        Returns:
        --------
        torch.Tensor
            Q-values for each action (batch_size, action_dim)
        """
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        return self.fc4(x)


class DQNRecommender:
    """
    Deep Q-Network (DQN) Recommender System.
    
    Uses deep reinforcement learning to learn optimal product recommendations
    through experience replay and target network stabilization.
    
    Parameters:
    -----------
    state_dim : int
        Dimension of state feature vector
    n_products : int
        Number of products (actions)
    db_path : str, default='data/recommender.db'
        Path to SQLite database
    gamma : float, default=0.99
        Discount factor for future rewards
    epsilon : float, default=1.0
        Initial exploration rate
    epsilon_min : float, default=0.1
        Minimum exploration rate
    epsilon_decay : float, default=0.995
        Epsilon decay rate per update
    learning_rate : float, default=0.001
        Learning rate for optimizer
    batch_size : int, default=64
        Batch size for training
    memory_size : int, default=50000
        Size of experience replay buffer
    target_update_freq : int, default=1000
        Frequency of target network updates
    """
    
    def __init__(
        self,
        state_dim: int,
        n_products: int,
        db_path: str = 'data/recommender.db',
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.1,
        epsilon_decay: float = 0.995,
        learning_rate: float = 0.001,
        batch_size: int = 64,
        memory_size: int = 50000,
        target_update_freq: int = 1000
    ):
        self.state_dim = state_dim
        self.n_products = n_products
        self.db_path = db_path
        
        # Networks
        self.policy_net = DQNetwork(state_dim, n_products)
        self.target_net = DQNetwork(state_dim, n_products)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()  # Target network in eval mode
        
        # Hyperparameters
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        
        # Experience replay
        self.memory = deque(maxlen=memory_size)
        
        # Training state
        self.steps = 0
        self.total_recommendations = 0
        self.total_updates = 0
        self.total_loss = 0.0
        
        # Optimizer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.loss_fn = nn.SmoothL1Loss()  # Huber loss
        
        logger.info(f"DQN Recommender initialized: state_dim={state_dim}, n_products={n_products}")
    
    def recommend(
        self,
        state: np.ndarray,
        top_k: int = 3,
        subscriber_id: Optional[int] = None,
        available_products: Optional[List[int]] = None
    ) -> List[Tuple[int, float]]:
        """
        Recommend top-k products using epsilon-greedy policy.
        
        Parameters:
        -----------
        state : np.ndarray
            State feature vector
        top_k : int, default=3
            Number of recommendations to return
        subscriber_id : int, optional
            Subscriber ID for logging
        available_products : list of int, optional
            List of available product IDs
            
        Returns:
        --------
        list of tuples
            List of (product_id, q_value) sorted by Q-value descending
        """
        # Validate state
        if state.shape[0] != self.state_dim:
            raise ValueError(
                f"State dimension mismatch. Expected {self.state_dim}, got {state.shape[0]}"
            )
        
        # Epsilon-greedy exploration
        if random.random() < self.epsilon:
            # Explore: random recommendations
            products_pool = (
                available_products if available_products is not None
                else list(range(self.n_products))
            )
            product_ids = random.sample(products_pool, min(top_k, len(products_pool)))
            scores = [0.5] * len(product_ids)
        else:
            # Exploit: use policy network
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                q_values = self.policy_net(state_tensor).squeeze()
                
                # Filter by available products if specified
                if available_products is not None:
                    mask = torch.zeros(self.n_products, dtype=torch.bool)
                    mask[available_products] = True
                    q_values[~mask] = float('-inf')
                
                top_indices = torch.topk(q_values, min(top_k, self.n_products)).indices.tolist()
                product_ids = top_indices
                scores = q_values[top_indices].tolist()
        
        recommendations = list(zip(product_ids, scores))
        
        # Log recommendations
        if subscriber_id is not None:
            self._log_recommendations(subscriber_id, recommendations)
        
        self.total_recommendations += 1
        
        return recommendations
    
    def update(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool = False
    ) -> Optional[float]:
        """
        Update DQN with new experience.
        
        Stores experience in replay buffer and performs training step
        if enough experiences are available.
        
        Parameters:
        -----------
        state : np.ndarray
            Current state
        action : int
            Action taken (product recommended)
        reward : float
            Reward received
        next_state : np.ndarray
            Next state
        done : bool, default=False
            Whether episode is done
            
        Returns:
        --------
        float or None
            Training loss if training occurred, None otherwise
        """
        # Validate inputs
        if state.shape[0] != self.state_dim:
            raise ValueError(f"State dimension mismatch")
        if not (0 <= action < self.n_products):
            raise ValueError(f"Invalid action {action}")
        
        # Store experience in replay buffer
        self.memory.append((state, action, reward, next_state, done))
        
        loss = None
        
        # Train on batch if enough experiences
        if len(self.memory) >= self.batch_size:
            loss = self._train_step()
            self.total_loss += loss
        
        # Update target network periodically
        self.steps += 1
        if self.steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
            logger.info(f"Target network updated at step {self.steps}")
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
            self.epsilon = max(self.epsilon_min, self.epsilon)
        
        self.total_updates += 1
        
        return loss
    
    def _train_step(self) -> float:
        """
        Perform one training step using experience replay.
        
        Returns:
        --------
        float
            Training loss
        """
        # Sample batch from memory
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # Convert to tensors
        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(dones)
        
        # Current Q values from policy network
        current_q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze()
        
        # Target Q values from target network
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1)[0]
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values
        
        # Compute loss
        loss = self.loss_fn(current_q_values, target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        
        self.optimizer.step()
        
        return loss.item()
    
    def save_checkpoint(self, version: int, checkpoint_dir: str = 'models') -> None:
        """
        Save model checkpoint to file and log to SQLite.
        
        Parameters:
        -----------
        version : int
            Version number for this checkpoint
        checkpoint_dir : str
            Directory to save checkpoint files
        """
        # Create checkpoint directory
        checkpoint_path = Path(checkpoint_dir)
        checkpoint_path.mkdir(exist_ok=True, parents=True)
        
        # Save model
        model_file = checkpoint_path / f'dqn_checkpoint_v{version}.pt'
        torch.save({
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'steps': self.steps,
            'total_recommendations': self.total_recommendations,
            'total_updates': self.total_updates,
            'total_loss': self.total_loss,
            'state_dim': self.state_dim,
            'n_products': self.n_products,
            'gamma': self.gamma,
            'learning_rate': self.learning_rate,
            'batch_size': self.batch_size,
        }, model_file)
        
        # Log to database
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO model_checkpoints 
                (algorithm, version, parameters, created_at)
                VALUES (?, ?, ?, ?)
            ''', ('DQN', version, str(model_file), datetime.now().isoformat()))
            conn.commit()
            conn.close()
            
            logger.info(f"✅ DQN Checkpoint v{version} saved to {model_file}")
            
        except sqlite3.Error as e:
            logger.warning(f"⚠️  Could not log checkpoint to database: {e}")
    
    @classmethod
    def load_checkpoint(
        cls,
        version: int,
        db_path: str = 'data/recommender.db',
        checkpoint_dir: str = 'models'
    ) -> 'DQNRecommender':
        """
        Load model from checkpoint file.
        
        Parameters:
        -----------
        version : int
            Version number to load
        db_path : str
            Path to database
        checkpoint_dir : str
            Directory containing checkpoint files
            
        Returns:
        --------
        DQNRecommender
            Loaded recommender instance
        """
        checkpoint_path = Path(checkpoint_dir) / f'dqn_checkpoint_v{version}.pt'
        
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path)
        
        # Create instance with saved hyperparameters
        recommender = cls(
            state_dim=checkpoint['state_dim'],
            n_products=checkpoint['n_products'],
            db_path=db_path,
            gamma=checkpoint['gamma'],
            learning_rate=checkpoint['learning_rate'],
            batch_size=checkpoint['batch_size']
        )
        
        # Load state
        recommender.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
        recommender.target_net.load_state_dict(checkpoint['target_net_state_dict'])
        recommender.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        recommender.epsilon = checkpoint['epsilon']
        recommender.steps = checkpoint['steps']
        recommender.total_recommendations = checkpoint.get('total_recommendations', 0)
        recommender.total_updates = checkpoint.get('total_updates', 0)
        recommender.total_loss = checkpoint.get('total_loss', 0.0)
        
        logger.info(f"✅ DQN Checkpoint v{version} loaded from {checkpoint_path}")
        
        return recommender
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get current model statistics.
        
        Returns:
        --------
        dict
            Model statistics
        """
        return {
            'algorithm': 'DQN',
            'state_dim': self.state_dim,
            'n_products': self.n_products,
            'epsilon': self.epsilon,
            'steps': self.steps,
            'total_recommendations': self.total_recommendations,
            'total_updates': self.total_updates,
            'avg_loss': self.total_loss / max(self.total_updates, 1),
            'memory_size': len(self.memory),
            'memory_capacity': self.memory.maxlen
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
                ''', (subscriber_id, product_id, 'DQN', float(score), rank, timestamp))
            
            conn.commit()
            conn.close()
            
        except sqlite3.Error as e:
            logger.warning(f"⚠️  Could not log recommendations: {e}")


# Reward calculation (same as LinUCB)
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
