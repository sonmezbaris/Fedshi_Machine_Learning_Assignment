#!/usr/bin/env python3
"""
Real-time Personalized Recommendation System using Hugging Face Transformers

This module implements a transformer-based recommendation system that learns
user preferences and provides real-time personalized recommendations.

Key Features:
- Transformer-based sequential recommendation
- Multi-modal embeddings (user, item, content features)
- Real-time inference capability
- Hybrid collaborative + content-based filtering
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoModel, AutoTokenizer, AutoConfig,
    BertModel, BertConfig, GPT2Model, GPT2Config
)
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import json
import logging
from dataclasses import dataclass

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class RecommendationConfig:
    """Configuration class for the recommendation model"""
    # Model architecture
    hidden_size: int = 768
    num_attention_heads: int = 12
    num_hidden_layers: int = 6
    intermediate_size: int = 3072
    max_sequence_length: int = 50
    
    # Embedding dimensions
    user_embedding_dim: int = 256
    item_embedding_dim: int = 256
    content_embedding_dim: int = 512
    
    # Training parameters
    dropout_prob: float = 0.1
    attention_dropout_prob: float = 0.1
    learning_rate: float = 2e-4
    batch_size: int = 64
    num_epochs: int = 10
    
    # Loss function weights
    rating_loss_weight: float = 1.0
    ranking_loss_weight: float = 0.5
    contrastive_loss_weight: float = 0.3
    
    # Data parameters
    min_interactions: int = 5
    negative_samples: int = 4
    
    # Real-time inference
    cache_size: int = 10000
    recommendation_batch_size: int = 32


class UserSequenceDataset(Dataset):
    """Dataset for sequential user interactions"""
    
    def __init__(self, 
                 interactions_df: pd.DataFrame,
                 users_df: pd.DataFrame,
                 books_df: pd.DataFrame,
                 config: RecommendationConfig):
        self.config = config
        self.interactions = interactions_df
        self.users = users_df
        self.books = books_df
        
        # Create mappings
        self.user_to_idx = {user_id: idx for idx, user_id in 
                           enumerate(users_df['User-ID'].unique())}
        self.idx_to_user = {idx: user_id for user_id, idx in self.user_to_idx.items()}
        
        self.item_to_idx = {isbn: idx for idx, isbn in 
                           enumerate(books_df['ISBN'].unique())}
        self.idx_to_item = {idx: isbn for isbn, idx in self.item_to_idx.items()}
        
        # Build user sequences
        self.user_sequences = self._build_user_sequences()
        
        # Cache book features
        self.book_features = self._prepare_book_features()
        self.user_features = self._prepare_user_features()
        
    def _build_user_sequences(self) -> Dict[int, List[Tuple]]:
        """Build interaction sequences for each user"""
        user_sequences = {}
        
        # Sort interactions by user and timestamp (if available)
        interactions_sorted = self.interactions.sort_values(['User-ID'])
        
        for user_id in self.user_to_idx.keys():
            user_interactions = interactions_sorted[
                interactions_sorted['User-ID'] == user_id
            ]
            
            if len(user_interactions) >= self.config.min_interactions:
                sequence = []
                for _, row in user_interactions.iterrows():
                    if row['ISBN'] in self.item_to_idx:
                        sequence.append((
                            self.item_to_idx[row['ISBN']],
                            row['Book-Rating'],
                            row.get('Is_Rated', 1)
                        ))
                
                if len(sequence) >= self.config.min_interactions:
                    user_sequences[self.user_to_idx[user_id]] = sequence
        
        logger.info(f"Built sequences for {len(user_sequences)} users")
        return user_sequences
    
    def _prepare_book_features(self) -> Dict[int, torch.Tensor]:
        """Prepare book content features"""
        book_features = {}
        
        for _, book in self.books.iterrows():
            if book['ISBN'] in self.item_to_idx:
                # Normalize numerical features
                features = []
                
                # Publication year (normalized)
                year = (book['Year-Of-Publication'] - 1900) / 125.0
                features.append(year)
                
                # Book age (normalized)
                age = book['Book_Age'] / 100.0
                features.append(age)
                
                # Popularity score (already normalized in preprocessing)
                features.append(book['Popularity_Score'] / 10.0)
                
                # Rating statistics
                features.extend([
                    book['Rating_Count'] / 1000.0,  # Normalized rating count
                    book['Avg_Rating'] / 10.0,     # Normalized avg rating
                    book['Rating_Std'] / 5.0       # Normalized std
                ])
                
                book_features[self.item_to_idx[book['ISBN']]] = torch.tensor(
                    features, dtype=torch.float32
                )
        
        return book_features
    
    def _prepare_user_features(self) -> Dict[int, torch.Tensor]:
        """Prepare user demographic features"""
        user_features = {}
        
        for _, user in self.users.iterrows():
            if user['User-ID'] in self.user_to_idx:
                features = []
                
                # Age (normalized)
                features.append(user['Age'] / 100.0)
                
                # User activity features
                features.extend([
                    user['Total_Ratings'] / 100.0,  # Normalized total ratings
                    user['Avg_Rating'] / 10.0,      # Normalized avg rating
                    user['Rating_Std'] / 5.0        # Normalized std
                ])
                
                user_features[self.user_to_idx[user['User-ID']]] = torch.tensor(
                    features, dtype=torch.float32
                )
        
        return user_features
    
    def __len__(self):
        return len(self.user_sequences)
    
    def __getitem__(self, idx):
        user_idx = list(self.user_sequences.keys())[idx]
        sequence = self.user_sequences[user_idx]
        
        # Create training sequence (input: history, target: next item)
        if len(sequence) <= self.config.max_sequence_length:
            input_items = [item[0] for item in sequence[:-1]]
            input_ratings = [item[1] for item in sequence[:-1]]
            target_item = sequence[-1][0]
            target_rating = sequence[-1][1]
        else:
            # Take last max_sequence_length items
            input_items = [item[0] for item in sequence[-self.config.max_sequence_length:-1]]
            input_ratings = [item[1] for item in sequence[-self.config.max_sequence_length:-1]]
            target_item = sequence[-1][0]
            target_rating = sequence[-1][1]
        
        # Pad sequences
        seq_len = len(input_items)
        if seq_len < self.config.max_sequence_length - 1:
            padding_len = self.config.max_sequence_length - 1 - seq_len
            input_items.extend([0] * padding_len)
            input_ratings.extend([0] * padding_len)
        
        # Generate negative samples
        negative_items = self._generate_negative_samples(
            user_idx, target_item, self.config.negative_samples
        )
        
        return {
            'user_idx': user_idx,
            'input_items': torch.tensor(input_items, dtype=torch.long),
            'input_ratings': torch.tensor(input_ratings, dtype=torch.float),
            'target_item': target_item,
            'target_rating': target_rating,
            'negative_items': torch.tensor(negative_items, dtype=torch.long),
            'sequence_length': seq_len
        }
    
    def _generate_negative_samples(self, user_idx: int, positive_item: int, 
                                 num_negatives: int) -> List[int]:
        """Generate negative samples for contrastive learning"""
        user_items = set([item[0] for item in self.user_sequences[user_idx]])
        all_items = set(self.item_to_idx.values())
        negative_candidates = list(all_items - user_items)
        
        if len(negative_candidates) >= num_negatives:
            return np.random.choice(negative_candidates, num_negatives, replace=False).tolist()
        else:
            return negative_candidates + [0] * (num_negatives - len(negative_candidates))


class MultiModalTransformerRecommender(nn.Module):
    """
    Multi-modal transformer-based recommendation model
    
    This model combines:
    1. Sequential patterns using transformer architecture
    2. User demographics and preferences
    3. Item content features
    4. Collaborative filtering signals
    """
    
    def __init__(self, config: RecommendationConfig, num_users: int, num_items: int):
        super().__init__()
        self.config = config
        self.num_users = num_users
        self.num_items = num_items
        
        # Embedding layers
        self.user_embedding = nn.Embedding(num_users, config.user_embedding_dim)
        self.item_embedding = nn.Embedding(num_items, config.item_embedding_dim)
        self.rating_embedding = nn.Embedding(11, 64)  # Ratings 0-10
        
        # Feature projections
        self.user_feature_projection = nn.Linear(4, config.user_embedding_dim)
        self.item_feature_projection = nn.Linear(6, config.item_embedding_dim)
        
        # Transformer configuration
        transformer_config = BertConfig(
            vocab_size=num_items,
            hidden_size=config.hidden_size,
            num_hidden_layers=config.num_hidden_layers,
            num_attention_heads=config.num_attention_heads,
            intermediate_size=config.intermediate_size,
            hidden_dropout_prob=config.dropout_prob,
            attention_probs_dropout_prob=config.attention_dropout_prob,
            max_position_embeddings=config.max_sequence_length,
            type_vocab_size=1,
            layer_norm_eps=1e-12,
        )
        
        self.transformer = BertModel(transformer_config)
        
        # Fusion layers
        self.sequence_projection = nn.Linear(config.hidden_size, config.hidden_size)
        self.user_projection = nn.Linear(config.user_embedding_dim * 2, config.hidden_size)
        self.item_projection = nn.Linear(config.item_embedding_dim * 2, config.hidden_size)
        
        # Multi-head attention for fusion
        self.fusion_attention = nn.MultiheadAttention(
            config.hidden_size, config.num_attention_heads, batch_first=True
        )
        
        # Output layers
        self.rating_predictor = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout_prob),
            nn.Linear(config.hidden_size // 2, 1)
        )
        
        self.ranking_predictor = nn.Sequential(
            nn.Linear(config.hidden_size * 2, config.hidden_size),
            nn.ReLU(),
            nn.Dropout(config.dropout_prob),
            nn.Linear(config.hidden_size, 1)
        )
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(config.hidden_size)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.xavier_uniform_(module.weight)
    
    def forward(self, 
                user_idx: torch.Tensor,
                input_items: torch.Tensor,
                input_ratings: torch.Tensor,
                target_items: torch.Tensor,
                user_features: Optional[torch.Tensor] = None,
                item_features: Optional[torch.Tensor] = None,
                sequence_lengths: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        
        batch_size = user_idx.size(0)
        
        # 1. User embeddings
        user_emb = self.user_embedding(user_idx)  # [batch_size, user_dim]
        
        if user_features is not None:
            user_feat_emb = self.user_feature_projection(user_features)
            user_emb = torch.cat([user_emb, user_feat_emb], dim=-1)
        else:
            user_emb = torch.cat([user_emb, user_emb], dim=-1)
        
        user_repr = self.user_projection(user_emb)  # [batch_size, hidden_size]
        
        # 2. Sequence modeling with transformer
        item_emb = self.item_embedding(input_items)  # [batch_size, seq_len, item_dim]
        rating_emb = self.rating_embedding(input_ratings.long())  # [batch_size, seq_len, rating_dim]
        
        # Combine item and rating embeddings
        sequence_input = torch.cat([item_emb, rating_emb], dim=-1)
        sequence_input = self.sequence_projection(sequence_input)
        
        # Create attention mask
        if sequence_lengths is not None:
            attention_mask = torch.zeros_like(input_items, dtype=torch.float)
            for i, length in enumerate(sequence_lengths):
                attention_mask[i, :length] = 1.0
        else:
            attention_mask = (input_items != 0).float()
        
        # Apply transformer
        transformer_output = self.transformer(
            inputs_embeds=sequence_input,
            attention_mask=attention_mask
        )
        
        # Get sequence representation (use [CLS] token equivalent)
        sequence_repr = transformer_output.last_hidden_state.mean(dim=1)  # [batch_size, hidden_size]
        
        # 3. Target item embeddings
        target_item_emb = self.item_embedding(target_items)  # [batch_size, item_dim]
        
        if item_features is not None:
            target_item_feat = self.item_feature_projection(item_features)
            target_item_emb = torch.cat([target_item_emb, target_item_feat], dim=-1)
        else:
            target_item_emb = torch.cat([target_item_emb, target_item_emb], dim=-1)
        
        target_item_repr = self.item_projection(target_item_emb)  # [batch_size, hidden_size]
        
        # 4. Multi-modal fusion using attention
        # Stack representations for attention
        fusion_input = torch.stack([user_repr, sequence_repr, target_item_repr], dim=1)
        
        fused_repr, _ = self.fusion_attention(
            fusion_input, fusion_input, fusion_input
        )
        
        # Combine all representations
        final_repr = fused_repr.mean(dim=1)
        final_repr = self.layer_norm(final_repr)
        
        # 5. Predictions
        # Rating prediction
        rating_pred = self.rating_predictor(final_repr).squeeze(-1)
        
        # Ranking prediction (for contrastive learning)
        user_item_repr = torch.cat([user_repr, target_item_repr], dim=-1)
        ranking_score = self.ranking_predictor(user_item_repr).squeeze(-1)
        
        return {
            'rating_prediction': rating_pred,
            'ranking_score': ranking_score,
            'user_representation': user_repr,
            'sequence_representation': sequence_repr,
            'item_representation': target_item_repr,
            'fused_representation': final_repr
        }
    
    def predict_top_k(self, 
                      user_idx: torch.Tensor,
                      user_history: torch.Tensor,
                      user_ratings: torch.Tensor,
                      candidate_items: torch.Tensor,
                      k: int = 10,
                      user_features: Optional[torch.Tensor] = None,
                      item_features: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict top-k recommendations for users
        
        Returns:
            top_items: [batch_size, k] - top k item indices
            top_scores: [batch_size, k] - top k scores
        """
        self.eval()
        with torch.no_grad():
            batch_size = user_idx.size(0)
            num_candidates = candidate_items.size(1)
            
            # Expand user history for all candidates
            user_idx_expanded = user_idx.unsqueeze(1).expand(-1, num_candidates)
            user_history_expanded = user_history.unsqueeze(1).expand(-1, num_candidates, -1)
            user_ratings_expanded = user_ratings.unsqueeze(1).expand(-1, num_candidates, -1)
            
            # Reshape for batch processing
            user_idx_flat = user_idx_expanded.reshape(-1)
            user_history_flat = user_history_expanded.reshape(-1, user_history.size(-1))
            user_ratings_flat = user_ratings_expanded.reshape(-1, user_ratings.size(-1))
            candidate_items_flat = candidate_items.reshape(-1)
            
            # Get predictions
            outputs = self.forward(
                user_idx_flat,
                user_history_flat,
                user_ratings_flat,
                candidate_items_flat,
                user_features,
                item_features
            )
            
            # Reshape scores
            scores = outputs['ranking_score'].reshape(batch_size, num_candidates)
            
            # Get top-k
            top_scores, top_indices = torch.topk(scores, k, dim=1)
            top_items = torch.gather(candidate_items, 1, top_indices)
            
            return top_items, top_scores


class RecommendationLoss(nn.Module):
    """
    Multi-objective loss function for recommendation system
    
    Combines:
    1. Rating prediction loss (MSE/MAE)
    2. Ranking loss (BPR/margin loss)
    3. Contrastive loss for representation learning
    """
    
    def __init__(self, config: RecommendationConfig):
        super().__init__()
        self.config = config
        
    def forward(self, 
                outputs: Dict[str, torch.Tensor],
                targets: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        
        # 1. Rating prediction loss
        rating_pred = outputs['rating_prediction']
        rating_target = targets['rating_target']
        
        # Use Huber loss for robustness to outliers
        rating_loss = F.huber_loss(rating_pred, rating_target, delta=1.0)
        
        # 2. Ranking loss (Bayesian Personalized Ranking)
        if 'negative_scores' in outputs:
            positive_scores = outputs['ranking_score']
            negative_scores = outputs['negative_scores']
            
            # BPR loss: log-sigmoid of positive - negative
            ranking_loss = -F.logsigmoid(positive_scores.unsqueeze(-1) - negative_scores).mean()
        else:
            ranking_loss = torch.tensor(0.0, device=rating_pred.device)
        
        # 3. Contrastive loss for representation learning
        if 'user_representation' in outputs and 'item_representation' in outputs:
            user_repr = outputs['user_representation']
            item_repr = outputs['item_representation']
            
            # Cosine similarity
            similarity = F.cosine_similarity(user_repr, item_repr, dim=-1)
            
            # Contrastive loss: maximize similarity for positive pairs
            contrastive_loss = 1.0 - similarity.mean()
        else:
            contrastive_loss = torch.tensor(0.0, device=rating_pred.device)
        
        # Combined loss
        total_loss = (
            self.config.rating_loss_weight * rating_loss +
            self.config.ranking_loss_weight * ranking_loss +
            self.config.contrastive_loss_weight * contrastive_loss
        )
        
        return {
            'total_loss': total_loss,
            'rating_loss': rating_loss,
            'ranking_loss': ranking_loss,
            'contrastive_loss': contrastive_loss
        }


if __name__ == "__main__":
    # Example usage and testing
    config = RecommendationConfig()
    
    # Create dummy data for testing
    num_users, num_items = 1000, 5000
    
    model = MultiModalTransformerRecommender(config, num_users, num_items)
    loss_fn = RecommendationLoss(config)
    
    # Test forward pass
    batch_size = 4
    user_idx = torch.randint(0, num_users, (batch_size,))
    input_items = torch.randint(0, num_items, (batch_size, config.max_sequence_length - 1))
    input_ratings = torch.randint(0, 11, (batch_size, config.max_sequence_length - 1)).float()
    target_items = torch.randint(0, num_items, (batch_size,))
    
    outputs = model(user_idx, input_items, input_ratings, target_items)
    
    print("Model architecture test passed!")
    print(f"Rating prediction shape: {outputs['rating_prediction'].shape}")
    print(f"Ranking score shape: {outputs['ranking_score'].shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
