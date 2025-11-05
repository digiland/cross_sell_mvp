"""
Business logic and filtering for recommendations.
"""

import sqlite3
import pandas as pd
from typing import List, Tuple, Optional
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class BusinessLogicFilter:
    """Applies business rules to filter/process recommendations."""
    
    def __init__(self, db_path: str = 'data/recommender.db'):
        self.db_path = db_path
        self._load_products()
    
    def _load_products(self):
        """Load products and metadata from database."""
        try:
            conn = sqlite3.connect(self.db_path)
            self.products = pd.read_sql('SELECT * FROM products', conn)
            conn.close()
            logger.info(f"Loaded {len(self.products)} products from database")
        except Exception as e:
            logger.warning(f"Could not load products from database: {e}. Using defaults.")
            self.products = None
    
    def filter_by_currency(
        self,
        recommendations: List[Tuple[int, float]],
        subscriber_currency: str
    ) -> List[Tuple[int, float]]:
        """
        Filter recommendations by currency preference.
        
        In practice, this could prioritize products offered in preferred currency.
        For MVP, we keep all products but could adjust scores.
        """
        # All products are available in both currencies (via conversion)
        # In real system, might deprioritize products not in preferred currency
        return recommendations
    
    def filter_by_price(
        self,
        recommendations: List[Tuple[int, float]],
        subscriber_id: int,
        avg_recharge_amount: float,
        price_threshold_ratio: float = 0.5
    ) -> List[Tuple[int, float]]:
        """
        Filter recommendations by price relative to subscriber's spending.
        
        Keep products where price <= avg_recharge_amount * price_threshold_ratio
        """
        if self.products is None:
            return recommendations
        
        max_price = avg_recharge_amount * price_threshold_ratio
        
        filtered = []
        for product_id, score in recommendations:
            try:
                product = self.products[self.products['product_id'] == product_id]
                if not product.empty:
                    price = product.iloc[0]['price_usd']
                    # Use default price if NULL
                    if pd.isna(price) or price is None:
                        price = 2.0  # Default affordable price
                    # Keep product if price is reasonable for subscriber
                    if price <= max_price or price <= avg_recharge_amount:
                        filtered.append((product_id, score))
            except Exception as e:
                logger.warning(f"Error filtering product {product_id}: {e}")
                filtered.append((product_id, score))  # Keep on error
        
        return filtered if filtered else recommendations  # Fallback to all if none pass
    
    def filter_by_subscriber_type(
        self,
        recommendations: List[Tuple[int, float]],
        subscriber_type: str
    ) -> List[Tuple[int, float]]:
        """
        Filter recommendations by subscriber type restrictions.
        
        - Prepaid: prefer affordable bundles
        - Postpaid: can recommend premium offerings
        - Hybrid: mixed recommendations
        - Staff: special staff-only products
        """
        if self.products is None:
            return recommendations
        
        filtered = []
        for product_id, score in recommendations:
            try:
                product = self.products[self.products['product_id'] == product_id]
                if product.empty:
                    filtered.append((product_id, score))
                    continue
                
                category = product.iloc[0]['category']
                price = product.iloc[0]['price_usd']
                
                # Apply subscriber-type specific rules
                if subscriber_type == 'Prepaid':
                    # Prefer cheaper bundles
                    if price < 10:
                        filtered.append((product_id, score * 1.2))  # Boost score
                    else:
                        filtered.append((product_id, score * 0.8))  # Reduce score
                
                elif subscriber_type == 'Postpaid':
                    # Can handle premium offerings
                    filtered.append((product_id, score))
                
                elif subscriber_type == 'Hybrid':
                    # Mixed approach
                    filtered.append((product_id, score))
                
                elif subscriber_type == 'Staff':
                    # All products available to staff
                    filtered.append((product_id, score * 1.1))  # Small boost
                
                else:
                    filtered.append((product_id, score))
            
            except Exception as e:
                logger.warning(f"Error applying subscriber type filter: {e}")
                filtered.append((product_id, score))
        
        # Re-sort by adjusted scores
        filtered.sort(key=lambda x: x[1], reverse=True)
        return filtered
    
    def filter_by_availability(
        self,
        recommendations: List[Tuple[int, float]],
    ) -> List[Tuple[int, float]]:
        """
        Filter out unavailable products.
        """
        if self.products is None:
            return recommendations
        
        filtered = []
        for product_id, score in recommendations:
            try:
                product = self.products[self.products['product_id'] == product_id]
                if not product.empty:
                    # Check if product is active/available
                    is_active = product.iloc[0].get('active', 1)
                    if is_active:
                        filtered.append((product_id, score))
            except Exception as e:
                logger.warning(f"Error checking availability: {e}")
                filtered.append((product_id, score))
        
        return filtered if filtered else recommendations
    
    def apply_all_filters(
        self,
        recommendations: List[Tuple[int, float]],
        subscriber_id: int,
        subscriber_type: str,
        avg_recharge_amount: float,
        preferred_currency: str
    ) -> List[Tuple[int, float]]:
        """
        Apply all business logic filters in sequence.
        """
        # 1. Filter by availability
        recommendations = self.filter_by_availability(recommendations)
        
        # 2. Filter by currency
        recommendations = self.filter_by_currency(recommendations, preferred_currency)
        
        # 3. Filter by price
        recommendations = self.filter_by_price(
            recommendations,
            subscriber_id,
            avg_recharge_amount
        )
        
        # 4. Filter by subscriber type
        recommendations = self.filter_by_subscriber_type(
            recommendations,
            subscriber_type
        )
        
        return recommendations
    
    def get_product_details(self, product_id: int) -> Optional[dict]:
        """Get product details for response."""
        if self.products is None:
            return None
        
        try:
            product = self.products[self.products['product_id'] == product_id]
            if not product.empty:
                row = product.iloc[0]
                price = float(row['price_usd'])
                
                # Handle NaN prices
                if pd.isna(price) or price <= 0:
                    price = 5.0  # Default price
                
                return {
                    'product_id': int(row['product_id']),
                    'category': str(row['category']),
                    'price_usd': price,
                    'name': str(row.get('name', f"Product {product_id}"))
                }
        except Exception as e:
            logger.warning(f"Error getting product details: {e}")
        
        return None
