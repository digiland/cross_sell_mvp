"""
A/B Testing assignment and routing logic.
"""

import random
import sqlite3
import logging
from typing import Literal
from datetime import datetime
import hashlib

logger = logging.getLogger(__name__)


class ABTestManager:
    """Manages A/B test assignments and routing."""
    
    def __init__(self, db_path: str = 'data/recommender.db', treatment_ratio: float = 0.5):
        """
        Initialize A/B test manager.
        
        Parameters:
        -----------
        db_path : str
            Path to SQLite database
        treatment_ratio : float
            Ratio of users assigned to treatment group (0-1)
            0.33 = 33% DQN, 33% LinUCB, 33% Random
            0.5 = 50% DQN, 50% Random
        """
        self.db_path = db_path
        self.treatment_ratio = treatment_ratio
    
    def get_assignment(
        self,
        subscriber_id: int,
        force_treatment: str = None
    ) -> Literal['dqn', 'linucb', 'random']:
        """
        Get A/B test assignment for subscriber.
        
        Uses consistent hashing so same subscriber always gets same treatment.
        
        Parameters:
        -----------
        subscriber_id : int
            Subscriber ID
        force_treatment : str
            Force specific treatment (for testing)
            
        Returns:
        --------
        str
            Treatment assignment: 'dqn', 'linucb', or 'random'
        """
        # Allow forced assignment for testing
        if force_treatment:
            if force_treatment not in ['dqn', 'linucb', 'random']:
                logger.warning(f"Invalid forced treatment: {force_treatment}")
            else:
                return force_treatment
        
        # Use consistent hashing for deterministic assignment
        hash_input = f"{subscriber_id}".encode()
        hash_value = int(hashlib.md5(hash_input).hexdigest(), 16)
        uniform_rand = (hash_value % 100) / 100.0
        
        # Assign based on ratios
        # Current: 33% DQN, 33% LinUCB, 34% Random
        if uniform_rand < 0.33:
            return 'dqn'
        elif uniform_rand < 0.66:
            return 'linucb'
        else:
            return 'random'
    
    def log_assignment(
        self,
        subscriber_id: int,
        treatment: str,
        request_id: str
    ):
        """Log assignment to database for audit trail."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            timestamp = datetime.utcnow().isoformat()
            
            # Check if table exists with correct schema, recreate if needed
            try:
                cursor.execute("""
                    INSERT INTO ab_test_assignments 
                    (request_id, subscriber_id, treatment, timestamp)
                    VALUES (?, ?, ?, ?)
                """, (request_id, subscriber_id, treatment, timestamp))
            except sqlite3.OperationalError:
                # Table doesn't exist or has wrong schema, create it
                cursor.execute("DROP TABLE IF EXISTS ab_test_assignments")
                cursor.execute("""
                    CREATE TABLE ab_test_assignments (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        request_id TEXT UNIQUE,
                        subscriber_id INTEGER,
                        treatment TEXT,
                        timestamp TEXT
                    )
                """)
                cursor.execute("""
                    INSERT INTO ab_test_assignments 
                    (request_id, subscriber_id, treatment, timestamp)
                    VALUES (?, ?, ?, ?)
                """, (request_id, subscriber_id, treatment, timestamp))
            
            conn.commit()
            conn.close()
        except Exception as e:
            logger.warning(f"Could not log assignment: {e}")
