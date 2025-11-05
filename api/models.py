"""
Pydantic models for API requests and responses.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from enum import Enum


class SubscriberType(str, Enum):
    """Subscriber types."""
    PREPAID = "Prepaid"
    POSTPAID = "Postpaid"
    HYBRID = "Hybrid"
    STAFF = "Staff"


class InteractionType(str, Enum):
    """Interaction types."""
    PURCHASE = "purchase"
    CLICK = "click"
    VIEW = "view"
    IGNORE = "ignore"
    DISMISS = "dismiss"


class RecommendRequest(BaseModel):
    """Request for recommendations."""
    subscriber_id: int = Field(..., description="Unique subscriber ID")
    subscriber_type: SubscriberType = Field(..., description="Type of subscriber")
    total_recharges: int = Field(..., ge=0, description="Total number of recharges")
    avg_recharge_amount: float = Field(..., gt=0, description="Average recharge amount in USD")
    preferred_currency: str = Field(default="USD", description="USD or ZWG")
    serviceclass: int = Field(..., description="Service class code")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of recommendations")
    
    class Config:
        schema_extra = {
            "example": {
                "subscriber_id": 12345,
                "subscriber_type": "Prepaid",
                "total_recharges": 25,
                "avg_recharge_amount": 15.50,
                "preferred_currency": "USD",
                "serviceclass": 368,
                "top_k": 3
            }
        }


class Product(BaseModel):
    """Product details."""
    product_id: int = Field(..., description="Product ID")
    category: str = Field(..., description="Product category (DATA_BUNDLE, VOICE_BUNDLE, SMS)")
    price_usd: float = Field(..., gt=0, description="Price in USD")
    name: Optional[str] = Field(None, description="Product name")
    score: float = Field(..., description="Recommendation score from model")


class RecommendResponse(BaseModel):
    """Response with recommendations."""
    subscriber_id: int
    treatment: str = Field(..., description="A/B test assignment (dqn, linucb, random)")
    request_id: str = Field(..., description="Unique request ID for tracking")
    recommendations: List[Product]
    timestamp: str


class FeedbackRequest(BaseModel):
    """Request to log user interaction/feedback."""
    request_id: str = Field(..., description="Request ID from recommendation")
    product_id: int = Field(..., description="Product that user interacted with")
    interaction: InteractionType = Field(..., description="Type of interaction")
    timestamp: Optional[str] = Field(None, description="Interaction timestamp")
    
    class Config:
        schema_extra = {
            "example": {
                "request_id": "req_abc123",
                "product_id": 42,
                "interaction": "purchase",
                "timestamp": "2025-11-05T14:30:00Z"
            }
        }


class FeedbackResponse(BaseModel):
    """Response after logging feedback."""
    success: bool
    message: str
    reward: Optional[float] = Field(None, description="Reward calculated for interaction")


class StatsResponse(BaseModel):
    """Response with aggregated statistics."""
    total_recommendations: int
    total_feedback: int
    by_treatment: Dict[str, Dict[str, Any]]
    conversion_rate: float
    avg_revenue: float
    timestamp: str
    
    class Config:
        schema_extra = {
            "example": {
                "total_recommendations": 1000,
                "total_feedback": 850,
                "by_treatment": {
                    "dqn": {
                        "recommendations": 400,
                        "conversions": 20,
                        "conversion_rate": 0.05
                    },
                    "linucb": {
                        "recommendations": 400,
                        "conversions": 15,
                        "conversion_rate": 0.0375
                    }
                },
                "conversion_rate": 0.0412,
                "avg_revenue": 125.50,
                "timestamp": "2025-11-05T14:30:00Z"
            }
        }


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    linucb_loaded: bool
    dqn_loaded: bool
    database_connected: bool
    timestamp: str
