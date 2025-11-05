"""
FastAPI application for cross-sell/upsell recommendations.

Main endpoints:
- POST /api/v1/recommend - Get recommendations for a subscriber
- POST /api/v1/feedback - Log interaction feedback
- GET /api/v1/stats - Get aggregated statistics
- GET /health - Health check

Usage:
    uvicorn api.main:app --reload
    # Visit http://localhost:8000/docs for interactive docs
"""

import logging
import uuid
import sqlite3
import numpy as np
from datetime import datetime
from typing import Optional
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from src.models.linucb import LinUCBRecommender, calculate_reward
from src.models.dqn import DQNRecommender
from api.models import (
    RecommendRequest, RecommendResponse, Product,
    FeedbackRequest, FeedbackResponse,
    StatsResponse, HealthResponse
)
from api.ab_test import ABTestManager
from api.business_logic import BusinessLogicFilter

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Cross-Sell/Upsell Recommendation API",
    description="Reinforcement learning based recommendation system using LinUCB and DQN",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
linucb_model = None
dqn_model = None
ab_test_manager = None
business_logic = None
db_path = 'data/recommender.db'

# Initialization flag
_initialized = False


def _ensure_initialized():
    """Ensure all components are initialized (lazy initialization)."""
    global linucb_model, dqn_model, ab_test_manager, business_logic, _initialized
    
    if _initialized:
        return
    
    logger.info("🔧 Lazy initialization of components...")
    
    try:
        # Initialize A/B test manager
        ab_test_manager = ABTestManager(db_path=db_path)
        logger.info("✅ A/B test manager initialized")
    except Exception as e:
        logger.error(f"❌ Failed to initialize A/B test manager: {e}")
    
    try:
        # Initialize business logic filter
        business_logic = BusinessLogicFilter(db_path=db_path)
        logger.info("✅ Business logic filter initialized")
    except Exception as e:
        logger.error(f"❌ Failed to initialize business logic: {e}")
    
    try:
        # Load LinUCB model
        linucb_model = LinUCBRecommender.load_checkpoint(
            version=999,
            db_path=db_path
        )
        logger.info("✅ LinUCB model loaded (v999)")
    except Exception as e:
        logger.warning(f"⚠️  Could not load LinUCB model: {e}. Creating fresh model.")
        try:
            linucb_model = LinUCBRecommender(
                n_features=10,
                n_products=84,
                alpha=0.5,
                db_path=db_path
            )
            logger.info("✅ Fresh LinUCB model created")
        except Exception as e2:
            logger.error(f"❌ Failed to create LinUCB model: {e2}")
    
    try:
        # Load DQN model
        dqn_model = DQNRecommender.load_checkpoint(
            version=999,
            db_path=db_path,
            checkpoint_dir='models'
        )
        logger.info("✅ DQN model loaded (v999)")
    except Exception as e:
        logger.warning(f"⚠️  Could not load DQN model: {e}. Creating fresh model.")
        try:
            dqn_model = DQNRecommender(
                state_dim=10,
                n_products=84,
                db_path=db_path,
                epsilon=0.1  # Low epsilon for inference
            )
            logger.info("✅ Fresh DQN model created")
        except Exception as e2:
            logger.error(f"❌ Failed to create DQN model: {e2}")
    
    _initialized = True
    logger.info("✅ Lazy initialization complete")


def random_recommender(state: np.ndarray, n_products: int = 84, top_k: int = 3):
    """Generate random recommendations for baseline."""
    product_ids = np.random.choice(n_products, size=top_k, replace=False)
    scores = [0.5] * top_k
    return list(zip(product_ids, scores))


@app.on_event("startup")
async def startup_event():
    """Initialize models on startup."""
    _ensure_initialized()


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    logger.info("🛑 Shutting down API...")


def build_state_vector(request: RecommendRequest) -> np.ndarray:
    """Convert request to state vector for models."""
    features = []
    
    # Subscriber type one-hot (4 features)
    sub_types = ['Prepaid', 'Postpaid', 'Hybrid', 'Staff']
    for st in sub_types:
        features.append(1.0 if request.subscriber_type == st else 0.0)
    
    # Service class (normalized)
    features.append(request.serviceclass / 1000.0)
    
    # Total recharges (log-normalized)
    features.append(np.log1p(request.total_recharges))
    
    # Average recharge amount (log-normalized)
    features.append(np.log1p(request.avg_recharge_amount))
    
    # Currency preference one-hot (2 features)
    features.append(1.0 if request.preferred_currency == 'USD' else 0.0)
    features.append(1.0 if request.preferred_currency == 'ZWG' else 0.0)
    
    # Bias term
    features.append(1.0)
    
    return np.array(features[:10])  # Ensure exactly 10 features


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    _ensure_initialized()
    
    linucb_ok = linucb_model is not None
    dqn_ok = dqn_model is not None
    
    db_ok = False
    try:
        conn = sqlite3.connect(db_path)
        conn.execute('SELECT 1')
        conn.close()
        db_ok = True
    except:
        pass
    
    return HealthResponse(
        status="healthy" if (linucb_ok and dqn_ok and db_ok) else "degraded",
        linucb_loaded=linucb_ok,
        dqn_loaded=dqn_ok,
        database_connected=db_ok,
        timestamp=datetime.utcnow().isoformat()
    )


@app.post("/api/v1/recommend", response_model=RecommendResponse)
async def recommend(
    request: RecommendRequest,
    force_treatment: Optional[str] = Query(None, description="Force specific treatment (dqn, linucb, random) for testing")
):
    """
    Get product recommendations for a subscriber.
    
    - Assigns subscriber to A/B test group (DQN, LinUCB, or Random)
    - Gets recommendations from assigned model
    - Applies business logic filters
    - Returns top-K recommendations
    """
    try:
        _ensure_initialized()
        
        # Generate request ID for tracking
        request_id = f"req_{uuid.uuid4().hex[:12]}"
        
        # Get A/B test assignment
        treatment = ab_test_manager.get_assignment(
            request.subscriber_id,
            force_treatment=force_treatment
        )
        
        # Log assignment
        ab_test_manager.log_assignment(
            request.subscriber_id,
            treatment,
            request_id
        )
        
        # Build state vector
        state = build_state_vector(request)
        
        # Get recommendations from model
        logger.info(f"[{request_id}] Getting recommendations from {treatment.upper()} "
                   f"for subscriber {request.subscriber_id}")
        
        if treatment == 'dqn':
            if dqn_model is None:
                raise HTTPException(status_code=503, detail="DQN model not loaded")
            recommendations = dqn_model.recommend(state, top_k=request.top_k)
        
        elif treatment == 'linucb':
            if linucb_model is None:
                raise HTTPException(status_code=503, detail="LinUCB model not loaded")
            recommendations = linucb_model.recommend(state, top_k=request.top_k)
        
        else:  # random
            recommendations = random_recommender(state, n_products=84, top_k=request.top_k)
        
        # Apply business logic filters
        recommendations = business_logic.apply_all_filters(
            recommendations,
            request.subscriber_id,
            request.subscriber_type,
            request.avg_recharge_amount,
            request.preferred_currency
        )
        
        # Build response
        products = []
        for product_id, score in recommendations[:request.top_k]:
            product_details = business_logic.get_product_details(product_id)
            if product_details:
                products.append(Product(
                    product_id=product_id,
                    category=product_details['category'],
                    price_usd=product_details['price_usd'],
                    name=product_details.get('name'),
                    score=float(score)
                ))
        
        logger.info(f"[{request_id}] Generated {len(products)} recommendations")
        
        return RecommendResponse(
            subscriber_id=request.subscriber_id,
            treatment=treatment,
            request_id=request_id,
            recommendations=products,
            timestamp=datetime.utcnow().isoformat()
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating recommendations: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


@app.post("/api/v1/feedback", response_model=FeedbackResponse)
async def feedback(request: FeedbackRequest):
    """
    Log user interaction feedback.
    
    Updates models based on user interaction and calculates reward.
    """
    try:
        _ensure_initialized()
        
        # Calculate reward
        product_price = 5.0  # Default, would be looked up in real system
        reward = calculate_reward(request.interaction.value, product_price)
        
        timestamp = request.timestamp or datetime.utcnow().isoformat()
        
        # Log feedback to database
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Create or recreate table with correct schema
        try:
            cursor.execute("""
                INSERT INTO feedback (request_id, product_id, interaction, reward, timestamp)
                VALUES (?, ?, ?, ?, ?)
            """, (request.request_id, request.product_id, request.interaction.value, reward, timestamp))
        except sqlite3.OperationalError:
            # Table doesn't exist or has wrong schema, create it
            cursor.execute("DROP TABLE IF EXISTS feedback")
            cursor.execute("""
                CREATE TABLE feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT,
                    product_id INTEGER,
                    interaction TEXT,
                    reward REAL,
                    timestamp TEXT
                )
            """)
            cursor.execute("""
                INSERT INTO feedback (request_id, product_id, interaction, reward, timestamp)
                VALUES (?, ?, ?, ?, ?)
            """, (request.request_id, request.product_id, request.interaction.value, reward, timestamp))
        
        conn.commit()
        conn.close()
        
        logger.info(f"[{request.request_id}] Logged feedback: {request.interaction.value} "
                   f"for product {request.product_id}, reward={reward:.4f}")
        
        return FeedbackResponse(
            success=True,
            message=f"Feedback logged successfully",
            reward=reward
        )
    
    except Exception as e:
        logger.error(f"Error logging feedback: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


@app.get("/api/v1/stats", response_model=StatsResponse)
async def stats():
    """
    Get aggregated statistics.
    
    Returns overall metrics and breakdown by treatment group.
    """
    try:
        _ensure_initialized()
        
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Get assignment stats
        cursor.execute("""
            SELECT treatment, COUNT(*) as count
            FROM ab_test_assignments
            GROUP BY treatment
        """)
        assignments = cursor.fetchall()
        
        # Get feedback stats
        cursor.execute("""
            SELECT interaction, COUNT(*) as count, SUM(reward) as total_reward
            FROM feedback
            GROUP BY interaction
        """)
        feedbacks = cursor.fetchall()
        
        # Get conversion rate (purchases / total feedback)
        cursor.execute("""
            SELECT COUNT(*) FROM feedback WHERE interaction='purchase'
        """)
        purchases = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM feedback")
        total_feedback = cursor.fetchone()[0]
        
        conn.close()
        
        # Build response
        total_recommendations = sum(count for _, count in assignments) if assignments else 0
        conversion_rate = (purchases / total_feedback * 100) if total_feedback > 0 else 0
        
        by_treatment = {}
        for treatment, count in (assignments or []):
            by_treatment[treatment] = {
                "recommendations": count,
                "conversions": 0,
                "conversion_rate": 0.0
            }
        
        avg_revenue = 100.0  # Placeholder
        
        return StatsResponse(
            total_recommendations=total_recommendations,
            total_feedback=total_feedback or 0,
            by_treatment=by_treatment,
            conversion_rate=conversion_rate / 100,
            avg_revenue=avg_revenue,
            timestamp=datetime.utcnow().isoformat()
        )
    
    except Exception as e:
        logger.error(f"Error getting stats: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


@app.get("/docs", include_in_schema=False)
async def get_docs():
    """Get OpenAPI documentation."""
    pass


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Cross-Sell/Upsell Recommendation API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
