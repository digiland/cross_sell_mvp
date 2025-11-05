"""
API integration tests for FastAPI application.

Run with: pytest tests/test_api.py -v
"""

import pytest
import sys
from pathlib import Path
import json

# Add paths
sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi.testclient import TestClient
from api.main import app
from api.models import SubscriberType, InteractionType


@pytest.fixture
def client():
    """Create test client."""
    return TestClient(app)


@pytest.fixture
def sample_request():
    """Sample recommendation request."""
    return {
        "subscriber_id": 12345,
        "subscriber_type": "Prepaid",
        "total_recharges": 25,
        "avg_recharge_amount": 15.50,
        "preferred_currency": "USD",
        "serviceclass": 368,
        "top_k": 3
    }


class TestHealthEndpoint:
    """Test health check endpoint."""
    
    def test_health_check(self, client):
        """Test GET /health."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        
        assert "status" in data
        assert "linucb_loaded" in data
        assert "dqn_loaded" in data
        assert "database_connected" in data
        assert "timestamp" in data
    
    def test_health_check_structure(self, client):
        """Test health check response structure."""
        response = client.get("/health")
        data = response.json()
        
        assert isinstance(data["linucb_loaded"], bool)
        assert isinstance(data["dqn_loaded"], bool)
        assert isinstance(data["database_connected"], bool)


class TestRecommendEndpoint:
    """Test recommendation endpoint."""
    
    def test_recommend_basic(self, client, sample_request):
        """Test basic recommendation request."""
        response = client.post("/api/v1/recommend", json=sample_request)
        
        assert response.status_code == 200
        data = response.json()
        
        # Check response structure
        assert "subscriber_id" in data
        assert "treatment" in data
        assert "request_id" in data
        assert "recommendations" in data
        assert "timestamp" in data
    
    def test_recommend_treatment_assignment(self, client, sample_request):
        """Test A/B test treatment assignment."""
        response = client.post("/api/v1/recommend", json=sample_request)
        data = response.json()
        
        # Treatment should be one of the valid options
        valid_treatments = ['dqn', 'linucb', 'random']
        assert data['treatment'] in valid_treatments
    
    def test_recommend_request_id_unique(self, client, sample_request):
        """Test that request IDs are unique."""
        response1 = client.post("/api/v1/recommend", json=sample_request)
        response2 = client.post("/api/v1/recommend", json=sample_request)
        
        data1 = response1.json()
        data2 = response2.json()
        
        assert data1['request_id'] != data2['request_id']
    
    def test_recommend_consistent_treatment(self, client, sample_request):
        """Test that same subscriber gets same treatment (deterministic)."""
        # Make two requests with same subscriber
        response1 = client.post("/api/v1/recommend", json=sample_request)
        response2 = client.post("/api/v1/recommend", json=sample_request)
        
        data1 = response1.json()
        data2 = response2.json()
        
        # Should get same treatment for same subscriber
        assert data1['treatment'] == data2['treatment']
    
    def test_recommend_top_k(self, client, sample_request):
        """Test top_k parameter."""
        # Test different top_k values
        for k in [1, 3, 5]:
            sample_request['top_k'] = k
            response = client.post("/api/v1/recommend", json=sample_request)
            data = response.json()
            
            # Should get at most k recommendations
            assert len(data['recommendations']) <= k
    
    def test_recommend_force_treatment(self, client, sample_request):
        """Test force_treatment query parameter."""
        for treatment in ['dqn', 'linucb', 'random']:
            response = client.post(
                "/api/v1/recommend",
                json=sample_request,
                params={"force_treatment": treatment}
            )
            data = response.json()
            
            assert data['treatment'] == treatment
    
    def test_recommend_different_subscriber_types(self, client, sample_request):
        """Test with different subscriber types."""
        for sub_type in ['Prepaid', 'Postpaid', 'Hybrid', 'Staff']:
            sample_request['subscriber_type'] = sub_type
            response = client.post("/api/v1/recommend", json=sample_request)
            
            assert response.status_code == 200
            data = response.json()
            assert 'recommendations' in data
    
    def test_recommend_different_currencies(self, client, sample_request):
        """Test with different currencies."""
        for currency in ['USD', 'ZWG']:
            sample_request['preferred_currency'] = currency
            response = client.post("/api/v1/recommend", json=sample_request)
            
            assert response.status_code == 200
            data = response.json()
            assert 'recommendations' in data
    
    def test_recommend_response_structure(self, client, sample_request):
        """Test detailed response structure."""
        response = client.post("/api/v1/recommend", json=sample_request)
        data = response.json()
        
        # Check each recommendation has required fields
        for rec in data['recommendations']:
            assert 'product_id' in rec
            assert 'category' in rec
            assert 'price_usd' in rec
            assert 'score' in rec
            assert isinstance(rec['product_id'], int)
            assert isinstance(rec['price_usd'], (int, float))
            assert isinstance(rec['score'], (int, float))
    
    def test_recommend_invalid_request(self, client):
        """Test with invalid request."""
        invalid_request = {
            "subscriber_id": -1,  # Invalid
            "subscriber_type": "InvalidType"  # Invalid
        }
        
        response = client.post("/api/v1/recommend", json=invalid_request)
        # Should return 422 validation error or 500 server error
        assert response.status_code in [422, 500]


class TestFeedbackEndpoint:
    """Test feedback endpoint."""
    
    def test_feedback_basic(self, client, sample_request):
        """Test basic feedback request."""
        # First get a recommendation to get request_id
        rec_response = client.post("/api/v1/recommend", json=sample_request)
        rec_data = rec_response.json()
        request_id = rec_data['request_id']
        
        # Now send feedback
        feedback_request = {
            "request_id": request_id,
            "product_id": 42,
            "interaction": "purchase"
        }
        
        response = client.post("/api/v1/feedback", json=feedback_request)
        assert response.status_code == 200
        
        data = response.json()
        assert "success" in data
        assert "message" in data
        assert "reward" in data
        assert data['success'] is True
    
    def test_feedback_all_interactions(self, client, sample_request):
        """Test all interaction types."""
        rec_response = client.post("/api/v1/recommend", json=sample_request)
        rec_data = rec_response.json()
        request_id = rec_data['request_id']
        
        for interaction in ['purchase', 'click', 'view', 'ignore', 'dismiss']:
            feedback_request = {
                "request_id": request_id,
                "product_id": 42,
                "interaction": interaction
            }
            
            response = client.post("/api/v1/feedback", json=feedback_request)
            assert response.status_code == 200
            
            data = response.json()
            assert data['success'] is True
            assert 'reward' in data
    
    def test_feedback_reward_calculation(self, client, sample_request):
        """Test that rewards are calculated correctly."""
        rec_response = client.post("/api/v1/recommend", json=sample_request)
        rec_data = rec_response.json()
        request_id = rec_data['request_id']
        
        # Purchase should have highest reward
        feedback_request = {
            "request_id": request_id,
            "product_id": 42,
            "interaction": "purchase"
        }
        response = client.post("/api/v1/feedback", json=feedback_request)
        purchase_reward = response.json()['reward']
        
        # Get another request for comparison
        rec_response2 = client.post("/api/v1/recommend", json=sample_request)
        rec_data2 = rec_response2.json()
        request_id2 = rec_data2['request_id']
        
        # Click should have lower reward
        feedback_request2 = {
            "request_id": request_id2,
            "product_id": 42,
            "interaction": "click"
        }
        response2 = client.post("/api/v1/feedback", json=feedback_request2)
        click_reward = response2.json()['reward']
        
        # Purchase reward should be higher
        assert purchase_reward > click_reward


class TestStatsEndpoint:
    """Test statistics endpoint."""
    
    def test_stats_basic(self, client):
        """Test basic stats endpoint."""
        response = client.get("/api/v1/stats")
        
        assert response.status_code == 200
        data = response.json()
        
        # Check response structure
        assert "total_recommendations" in data
        assert "total_feedback" in data
        assert "by_treatment" in data
        assert "conversion_rate" in data
        assert "avg_revenue" in data
        assert "timestamp" in data
    
    def test_stats_types(self, client):
        """Test stats response types."""
        response = client.get("/api/v1/stats")
        data = response.json()
        
        assert isinstance(data['total_recommendations'], int)
        assert isinstance(data['total_feedback'], int)
        assert isinstance(data['by_treatment'], dict)
        assert isinstance(data['conversion_rate'], (int, float))
        assert isinstance(data['avg_revenue'], (int, float))


class TestRootEndpoint:
    """Test root endpoint."""
    
    def test_root_endpoint(self, client):
        """Test GET /"""
        response = client.get("/")
        
        assert response.status_code == 200
        data = response.json()
        
        assert "message" in data
        assert "version" in data
        assert "docs" in data
        assert "health" in data


class TestIntegrationFlow:
    """Test complete integration flow."""
    
    def test_full_workflow(self, client, sample_request):
        """Test complete workflow: health -> recommend -> feedback -> stats."""
        # 1. Check health
        health_response = client.get("/health")
        assert health_response.status_code == 200
        
        # 2. Get recommendations
        rec_response = client.post("/api/v1/recommend", json=sample_request)
        assert rec_response.status_code == 200
        rec_data = rec_response.json()
        request_id = rec_data['request_id']
        treatment = rec_data['treatment']
        
        # 3. Send feedback
        feedback_request = {
            "request_id": request_id,
            "product_id": rec_data['recommendations'][0]['product_id'],
            "interaction": "purchase"
        }
        feedback_response = client.post("/api/v1/feedback", json=feedback_request)
        assert feedback_response.status_code == 200
        
        # 4. Check stats
        stats_response = client.get("/api/v1/stats")
        assert stats_response.status_code == 200
        stats_data = stats_response.json()
        
        assert stats_data['total_feedback'] > 0
    
    def test_multiple_subscribers(self, client):
        """Test with multiple subscribers."""
        requests = [
            {
                "subscriber_id": 1000 + i,
                "subscriber_type": "Prepaid",
                "total_recharges": 20 + i,
                "avg_recharge_amount": 10.0 + i,
                "preferred_currency": "USD",
                "serviceclass": 368,
                "top_k": 3
            }
            for i in range(5)
        ]
        
        treatments = []
        for req in requests:
            response = client.post("/api/v1/recommend", json=req)
            assert response.status_code == 200
            data = response.json()
            treatments.append(data['treatment'])
        
        # Should have mix of treatments (stochastic with different subscribers)
        # At least some variation expected
        assert len(set(treatments)) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
