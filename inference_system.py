#!/usr/bin/env python3
"""
Real-time Inference System for Transformer-based Recommendation

This module provides real-time recommendation inference with:
- Fast candidate generation and ranking
- Caching for improved performance
- Batch processing for multiple users
- Real-time API endpoints
- Cold start handling
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
import logging
import json
import pickle
import time
from datetime import datetime, timedelta
from functools import lru_cache
import redis
from flask import Flask, request, jsonify
from dataclasses import dataclass
import threading
from queue import Queue
import warnings
warnings.filterwarnings('ignore')

from model_architecture import MultiModalTransformerRecommender, RecommendationConfig
from training_pipeline import RecommendationTrainer

logger = logging.getLogger(__name__)


@dataclass
class InferenceConfig:
    """Configuration for inference system"""
    model_path: str = "models/best_model.pt"
    device: str = "auto"  # "auto", "cpu", "cuda"
    batch_size: int = 32
    max_candidates: int = 1000
    default_k: int = 10
    cache_ttl: int = 3600  # 1 hour
    enable_redis: bool = False
    redis_host: str = "localhost"
    redis_port: int = 6379
    api_port: int = 5000
    enable_batch_processing: bool = True
    batch_timeout: float = 0.1  # seconds


class RecommendationCache:
    """Caching system for recommendations"""
    
    def __init__(self, config: InferenceConfig):
        self.config = config
        self.local_cache = {}
        self.cache_timestamps = {}
        
        # Initialize Redis if enabled
        self.redis_client = None
        if config.enable_redis:
            try:
                import redis
                self.redis_client = redis.Redis(
                    host=config.redis_host, 
                    port=config.redis_port, 
                    decode_responses=True
                )
                self.redis_client.ping()
                logger.info("Redis cache connected successfully")
            except Exception as e:
                logger.warning(f"Failed to connect to Redis: {e}")
                self.redis_client = None
    
    def _is_cache_valid(self, timestamp: float) -> bool:
        """Check if cache entry is still valid"""
        return time.time() - timestamp < self.config.cache_ttl
    
    def get(self, key: str) -> Optional[Dict]:
        """Get recommendations from cache"""
        # Try Redis first
        if self.redis_client:
            try:
                cached_data = self.redis_client.get(key)
                if cached_data:
                    return json.loads(cached_data)
            except Exception as e:
                logger.warning(f"Redis get error: {e}")
        
        # Try local cache
        if key in self.local_cache and key in self.cache_timestamps:
            if self._is_cache_valid(self.cache_timestamps[key]):
                return self.local_cache[key]
            else:
                # Remove expired entry
                del self.local_cache[key]
                del self.cache_timestamps[key]
        
        return None
    
    def set(self, key: str, value: Dict):
        """Store recommendations in cache"""
        # Store in Redis
        if self.redis_client:
            try:
                self.redis_client.setex(
                    key, 
                    self.config.cache_ttl, 
                    json.dumps(value)
                )
            except Exception as e:
                logger.warning(f"Redis set error: {e}")
        
        # Store in local cache
        self.local_cache[key] = value
        self.cache_timestamps[key] = time.time()
        
        # Cleanup old entries
        self._cleanup_local_cache()
    
    def _cleanup_local_cache(self):
        """Remove expired entries from local cache"""
        current_time = time.time()
        expired_keys = [
            key for key, timestamp in self.cache_timestamps.items()
            if current_time - timestamp > self.config.cache_ttl
        ]
        
        for key in expired_keys:
            self.local_cache.pop(key, None)
            self.cache_timestamps.pop(key, None)


class ColdStartHandler:
    """Handle recommendations for new users/items"""
    
    def __init__(self, dataset, config: InferenceConfig):
        self.dataset = dataset
        self.config = config
        
        # Precompute popular items for cold start
        self.popular_items = self._get_popular_items()
        self.trending_items = self._get_trending_items()
        
        # Create demographic-based recommendations
        self.demographic_recommendations = self._create_demographic_recommendations()
    
    def _get_popular_items(self, min_ratings: int = 20) -> List[int]:
        """Get globally popular items"""
        item_popularity = {}
        
        for isbn in self.dataset.item_to_idx.keys():
            book_data = self.dataset.books[self.dataset.books['ISBN'] == isbn]
            if not book_data.empty:
                rating_count = book_data.iloc[0]['Rating_Count']
                avg_rating = book_data.iloc[0]['Avg_Rating']
                
                if rating_count >= min_ratings:
                    # Weighted popularity score
                    popularity = rating_count * (avg_rating / 10.0)
                    item_popularity[self.dataset.item_to_idx[isbn]] = popularity
        
        # Sort by popularity
        sorted_items = sorted(item_popularity.items(), key=lambda x: x[1], reverse=True)
        return [item_id for item_id, _ in sorted_items[:100]]
    
    def _get_trending_items(self) -> List[int]:
        """Get trending items (recent popular books)"""
        current_year = datetime.now().year
        recent_books = self.dataset.books[
            self.dataset.books['Year-Of-Publication'] >= current_year - 5
        ]
        
        trending_items = []
        for _, book in recent_books.iterrows():
            if book['ISBN'] in self.dataset.item_to_idx:
                if book['Rating_Count'] >= 10:  # Minimum ratings
                    trending_items.append(self.dataset.item_to_idx[book['ISBN']])
        
        return trending_items[:50]
    
    def _create_demographic_recommendations(self) -> Dict[str, List[int]]:
        """Create recommendations based on demographics"""
        demo_recs = {}
        
        # Age-based recommendations
        age_groups = ['18-25', '26-35', '36-50', '51-65']
        for age_group in age_groups:
            users_in_group = self.dataset.users[
                self.dataset.users['Age_Group'] == age_group
            ]['User-ID'].tolist()
            
            if users_in_group:
                # Get popular items for this age group
                group_ratings = self.dataset.interactions[
                    self.dataset.interactions['User-ID'].isin(users_in_group)
                ]
                
                item_scores = group_ratings.groupby('ISBN').agg({
                    'Book-Rating': ['count', 'mean']
                }).round(2)
                
                item_scores.columns = ['count', 'mean_rating']
                item_scores = item_scores[item_scores['count'] >= 5]
                item_scores['score'] = item_scores['count'] * item_scores['mean_rating']
                
                top_items = item_scores.sort_values('score', ascending=False).head(20)
                demo_recs[f'age_{age_group}'] = [
                    self.dataset.item_to_idx[isbn] for isbn in top_items.index 
                    if isbn in self.dataset.item_to_idx
                ]
        
        return demo_recs
    
    def get_cold_start_recommendations(self, 
                                     user_features: Optional[Dict] = None,
                                     k: int = 10) -> List[int]:
        """Get recommendations for cold start scenarios"""
        if user_features and 'age_group' in user_features:
            # Use demographic-based recommendations
            age_group = user_features['age_group']
            if f'age_{age_group}' in self.demographic_recommendations:
                return self.demographic_recommendations[f'age_{age_group}'][:k]
        
        # Default to popular items
        return self.popular_items[:k]


class BatchProcessor:
    """Batch processing for multiple recommendation requests"""
    
    def __init__(self, model, dataset, config: InferenceConfig):
        self.model = model
        self.dataset = dataset
        self.config = config
        self.request_queue = Queue()
        self.response_dict = {}
        self.processing_thread = None
        self.is_running = False
    
    def start(self):
        """Start batch processing thread"""
        self.is_running = True
        self.processing_thread = threading.Thread(target=self._process_batches)
        self.processing_thread.start()
        logger.info("Batch processor started")
    
    def stop(self):
        """Stop batch processing thread"""
        self.is_running = False
        if self.processing_thread:
            self.processing_thread.join()
        logger.info("Batch processor stopped")
    
    def add_request(self, request_id: str, user_data: Dict) -> str:
        """Add recommendation request to batch queue"""
        self.request_queue.put((request_id, user_data))
        return request_id
    
    def get_result(self, request_id: str, timeout: float = 5.0) -> Optional[Dict]:
        """Get batch processing result"""
        start_time = time.time()
        while time.time() - start_time < timeout:
            if request_id in self.response_dict:
                result = self.response_dict.pop(request_id)
                return result
            time.sleep(0.01)
        return None
    
    def _process_batches(self):
        """Process recommendation requests in batches"""
        while self.is_running:
            requests = []
            
            # Collect requests for batching
            start_time = time.time()
            while (len(requests) < self.config.batch_size and 
                   time.time() - start_time < self.config.batch_timeout):
                try:
                    request = self.request_queue.get_nowait()
                    requests.append(request)
                except:
                    time.sleep(0.001)
            
            if requests:
                self._process_batch(requests)
    
    def _process_batch(self, requests: List[Tuple[str, Dict]]):
        """Process a batch of requests"""
        try:
            request_ids = [req[0] for req in requests]
            user_data_list = [req[1] for req in requests]
            
            # Batch inference (simplified - would need proper implementation)
            for request_id, user_data in zip(request_ids, user_data_list):
                # This is a placeholder - actual batch processing would be more complex
                recommendations = self._get_single_recommendation(user_data)
                self.response_dict[request_id] = recommendations
                
        except Exception as e:
            logger.error(f"Batch processing error: {e}")
            # Set error responses
            for request_id, _ in requests:
                self.response_dict[request_id] = {'error': str(e)}
    
    def _get_single_recommendation(self, user_data: Dict) -> Dict:
        """Get recommendation for a single user (placeholder)"""
        # This would contain the actual recommendation logic
        return {
            'recommendations': [1, 2, 3, 4, 5],
            'scores': [0.9, 0.8, 0.7, 0.6, 0.5],
            'processing_time': 0.1
        }


class RecommendationInference:
    """Main inference system for real-time recommendations"""
    
    def __init__(self, config: InferenceConfig):
        self.config = config
        self.device = self._setup_device()
        
        # Load model and dataset
        self.model, self.dataset, self.model_config = self._load_model()
        
        # Initialize components
        self.cache = RecommendationCache(config)
        self.cold_start_handler = ColdStartHandler(self.dataset, config)
        
        # Initialize batch processor if enabled
        self.batch_processor = None
        if config.enable_batch_processing:
            self.batch_processor = BatchProcessor(self.model, self.dataset, config)
            self.batch_processor.start()
        
        logger.info("Recommendation inference system initialized")
    
    def _setup_device(self) -> torch.device:
        """Setup computation device"""
        if self.config.device == "auto":
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            device = torch.device(self.config.device)
        
        logger.info(f"Using device: {device}")
        return device
    
    def _load_model(self) -> Tuple[nn.Module, object, RecommendationConfig]:
        """Load trained model and dataset"""
        logger.info(f"Loading model from {self.config.model_path}")
        
        checkpoint = torch.load(self.config.model_path, map_location=self.device)
        
        # Reconstruct config
        model_config = RecommendationConfig(**checkpoint['config'])
        
        # Load model
        model = MultiModalTransformerRecommender(
            model_config, 
            checkpoint['num_users'], 
            checkpoint['num_items']
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        # Load dataset (would need to be saved during training)
        # For now, we'll create a placeholder
        dataset = None  # This should be loaded from saved dataset
        
        logger.info("Model loaded successfully")
        return model, dataset, model_config
    
    def get_recommendations(self, 
                          user_id: Optional[int] = None,
                          user_history: Optional[List[Dict]] = None,
                          user_features: Optional[Dict] = None,
                          k: int = None,
                          exclude_seen: bool = True,
                          enable_cache: bool = True) -> Dict:
        """
        Get recommendations for a user
        
        Args:
            user_id: User ID (if existing user)
            user_history: List of user interactions [{item_id, rating, timestamp}]
            user_features: User demographic features
            k: Number of recommendations
            exclude_seen: Whether to exclude already seen items
            enable_cache: Whether to use caching
            
        Returns:
            Dictionary with recommendations and metadata
        """
        start_time = time.time()
        k = k or self.config.default_k
        
        # Create cache key
        cache_key = self._create_cache_key(user_id, user_history, user_features, k)
        
        # Check cache
        if enable_cache:
            cached_result = self.cache.get(cache_key)
            if cached_result:
                cached_result['from_cache'] = True
                cached_result['processing_time'] = time.time() - start_time
                return cached_result
        
        try:
            # Handle different scenarios
            if user_id is None and (user_history is None or len(user_history) == 0):
                # Cold start - new user
                recommendations = self._handle_cold_start(user_features, k)
            elif user_id is not None and user_id in self.dataset.user_to_idx:
                # Existing user
                recommendations = self._get_existing_user_recommendations(
                    user_id, k, exclude_seen
                )
            elif user_history is not None and len(user_history) > 0:
                # New user with history
                recommendations = self._get_history_based_recommendations(
                    user_history, user_features, k, exclude_seen
                )
            else:
                # Fallback to cold start
                recommendations = self._handle_cold_start(user_features, k)
            
            # Prepare result
            result = {
                'recommendations': recommendations,
                'user_id': user_id,
                'k': k,
                'processing_time': time.time() - start_time,
                'from_cache': False,
                'timestamp': datetime.now().isoformat()
            }
            
            # Cache result
            if enable_cache:
                self.cache.set(cache_key, result)
            
            return result
            
        except Exception as e:
            logger.error(f"Recommendation error: {e}")
            # Fallback to popular items
            fallback_recs = self.cold_start_handler.get_cold_start_recommendations(
                user_features, k
            )
            
            return {
                'recommendations': [{'item_id': item_id, 'score': 1.0 - i*0.1} 
                                  for i, item_id in enumerate(fallback_recs)],
                'error': str(e),
                'fallback': True,
                'processing_time': time.time() - start_time
            }
    
    def _create_cache_key(self, user_id, user_history, user_features, k) -> str:
        """Create cache key for request"""
        key_parts = [
            f"user_{user_id}" if user_id else "new_user",
            f"k_{k}"
        ]
        
        if user_history:
            history_hash = hash(tuple(sorted([(h['item_id'], h['rating']) 
                                            for h in user_history])))
            key_parts.append(f"hist_{history_hash}")
        
        if user_features:
            features_hash = hash(tuple(sorted(user_features.items())))
            key_parts.append(f"feat_{features_hash}")
        
        return "_".join(key_parts)
    
    def _handle_cold_start(self, user_features: Optional[Dict], k: int) -> List[Dict]:
        """Handle cold start scenario"""
        item_ids = self.cold_start_handler.get_cold_start_recommendations(
            user_features, k
        )
        
        return [
            {
                'item_id': item_id,
                'score': 1.0 - i * 0.05,  # Decreasing scores
                'reason': 'cold_start'
            }
            for i, item_id in enumerate(item_ids)
        ]
    
    def _get_existing_user_recommendations(self, 
                                         user_id: int, 
                                         k: int, 
                                         exclude_seen: bool) -> List[Dict]:
        """Get recommendations for existing user"""
        # This would contain the actual model inference
        # Placeholder implementation
        popular_items = self.cold_start_handler.popular_items[:k]
        
        return [
            {
                'item_id': item_id,
                'score': 0.9 - i * 0.05,
                'reason': 'collaborative_filtering'
            }
            for i, item_id in enumerate(popular_items)
        ]
    
    def _get_history_based_recommendations(self, 
                                         user_history: List[Dict],
                                         user_features: Optional[Dict],
                                         k: int,
                                         exclude_seen: bool) -> List[Dict]:
        """Get recommendations based on user history"""
        # This would contain the actual model inference with history
        # Placeholder implementation
        popular_items = self.cold_start_handler.popular_items[:k]
        
        return [
            {
                'item_id': item_id,
                'score': 0.85 - i * 0.05,
                'reason': 'content_based'
            }
            for i, item_id in enumerate(popular_items)
        ]
    
    def get_batch_recommendations(self, requests: List[Dict]) -> List[Dict]:
        """Get recommendations for multiple users in batch"""
        if self.batch_processor:
            # Use batch processor
            request_ids = []
            for i, req in enumerate(requests):
                request_id = f"batch_{int(time.time())}_{i}"
                self.batch_processor.add_request(request_id, req)
                request_ids.append(request_id)
            
            # Collect results
            results = []
            for request_id in request_ids:
                result = self.batch_processor.get_result(request_id)
                results.append(result or {'error': 'timeout'})
            
            return results
        else:
            # Process sequentially
            return [self.get_recommendations(**req) for req in requests]
    
    def get_similar_items(self, item_id: int, k: int = 10) -> List[Dict]:
        """Get similar items to a given item"""
        # This would use item embeddings from the model
        # Placeholder implementation
        return [
            {
                'item_id': item_id + i + 1,
                'similarity_score': 0.9 - i * 0.05,
                'reason': 'content_similarity'
            }
            for i in range(k)
        ]
    
    def explain_recommendation(self, user_id: int, item_id: int) -> Dict:
        """Provide explanation for why an item was recommended"""
        # This would analyze the model's attention weights and features
        # Placeholder implementation
        return {
            'user_id': user_id,
            'item_id': item_id,
            'explanation': 'Based on your reading history and similar users',
            'confidence': 0.85,
            'factors': [
                {'factor': 'user_preferences', 'weight': 0.4},
                {'factor': 'item_popularity', 'weight': 0.3},
                {'factor': 'content_similarity', 'weight': 0.3}
            ]
        }
    
    def __del__(self):
        """Cleanup when inference system is destroyed"""
        if self.batch_processor:
            self.batch_processor.stop()


# Flask API for real-time recommendations
def create_recommendation_api(inference_system: RecommendationInference) -> Flask:
    """Create Flask API for recommendation system"""
    app = Flask(__name__)
    
    @app.route('/recommend', methods=['POST'])
    def get_recommendations():
        try:
            data = request.get_json()
            
            result = inference_system.get_recommendations(
                user_id=data.get('user_id'),
                user_history=data.get('user_history'),
                user_features=data.get('user_features'),
                k=data.get('k', 10),
                exclude_seen=data.get('exclude_seen', True),
                enable_cache=data.get('enable_cache', True)
            )
            
            return jsonify(result)
            
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    
    @app.route('/batch_recommend', methods=['POST'])
    def get_batch_recommendations():
        try:
            data = request.get_json()
            requests = data.get('requests', [])
            
            results = inference_system.get_batch_recommendations(requests)
            
            return jsonify({'results': results})
            
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    
    @app.route('/similar', methods=['POST'])
    def get_similar_items():
        try:
            data = request.get_json()
            
            result = inference_system.get_similar_items(
                item_id=data['item_id'],
                k=data.get('k', 10)
            )
            
            return jsonify({'similar_items': result})
            
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    
    @app.route('/explain', methods=['POST'])
    def explain_recommendation():
        try:
            data = request.get_json()
            
            result = inference_system.explain_recommendation(
                user_id=data['user_id'],
                item_id=data['item_id']
            )
            
            return jsonify(result)
            
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    
    @app.route('/health', methods=['GET'])
    def health_check():
        return jsonify({
            'status': 'healthy',
            'timestamp': datetime.now().isoformat(),
            'device': str(inference_system.device)
        })
    
    return app


if __name__ == "__main__":
    # Initialize inference system
    config = InferenceConfig(
        model_path="models/best_model.pt",
        enable_batch_processing=True,
        enable_redis=False
    )
    
    inference_system = RecommendationInference(config)
    
    # Create and run API
    app = create_recommendation_api(inference_system)
    app.run(host='0.0.0.0', port=config.api_port, debug=False)
