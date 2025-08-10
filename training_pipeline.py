#!/usr/bin/env python3
"""
Training Pipeline for Transformer-based Recommendation System

This module implements the complete training pipeline including:
- Data loading and preprocessing
- Model training with multiple objectives
- Validation and early stopping
- Model checkpointing and logging
- Hyperparameter optimization
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from transformers import get_linear_schedule_with_warmup
import wandb
from tqdm import tqdm
import json
import os
from datetime import datetime
import logging
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

from model_architecture import (
    MultiModalTransformerRecommender, 
    RecommendationLoss,
    UserSequenceDataset,
    RecommendationConfig
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RecommendationTrainer:
    """Complete training pipeline for the recommendation system"""
    
    def __init__(self, config: RecommendationConfig, model_save_dir: str = "models"):
        self.config = config
        self.model_save_dir = model_save_dir
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create directories
        os.makedirs(model_save_dir, exist_ok=True)
        os.makedirs("logs", exist_ok=True)
        os.makedirs("checkpoints", exist_ok=True)
        
        # Initialize logging
        self.writer = SummaryWriter(f"logs/recommendation_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        
        # Training state
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.loss_fn = None
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.training_history = []
        
    def load_data(self, data_path: str = "data/processed/") -> Tuple[DataLoader, DataLoader, DataLoader]:
        """Load and prepare data loaders"""
        logger.info("Loading processed datasets...")
        
        # Load processed data
        users_df = pd.read_csv(f"{data_path}users_processed.csv")
        books_df = pd.read_csv(f"{data_path}books_processed.csv")
        ratings_df = pd.read_csv(f"{data_path}ratings_processed.csv")
        
        logger.info(f"Loaded {len(users_df)} users, {len(books_df)} books, {len(ratings_df)} ratings")
        
        # Filter users with sufficient interactions
        user_counts = ratings_df['User-ID'].value_counts()
        active_users = user_counts[user_counts >= self.config.min_interactions].index
        
        filtered_ratings = ratings_df[ratings_df['User-ID'].isin(active_users)].copy()
        filtered_users = users_df[users_df['User-ID'].isin(active_users)].copy()
        
        logger.info(f"Filtered to {len(filtered_users)} active users with {len(filtered_ratings)} ratings")
        
        # Create dataset
        dataset = UserSequenceDataset(filtered_ratings, filtered_users, books_df, self.config)
        
        # Split dataset
        train_size = int(0.8 * len(dataset))
        val_size = int(0.1 * len(dataset))
        test_size = len(dataset) - train_size - val_size
        
        train_dataset, val_dataset, test_dataset = random_split(
            dataset, [train_size, val_size, test_size],
            generator=torch.Generator().manual_seed(42)
        )
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        # Store dataset info
        self.num_users = len(dataset.user_to_idx)
        self.num_items = len(dataset.item_to_idx)
        self.dataset = dataset
        
        logger.info(f"Created data loaders: train={len(train_loader)}, val={len(val_loader)}, test={len(test_loader)}")
        
        return train_loader, val_loader, test_loader
    
    def initialize_model(self):
        """Initialize model, optimizer, and loss function"""
        logger.info("Initializing model...")
        
        # Create model
        self.model = MultiModalTransformerRecommender(
            self.config, self.num_users, self.num_items
        ).to(self.device)
        
        # Create loss function
        self.loss_fn = RecommendationLoss(self.config)
        
        # Create optimizer with different learning rates for different components
        transformer_params = []
        embedding_params = []
        other_params = []
        
        for name, param in self.model.named_parameters():
            if 'transformer' in name:
                transformer_params.append(param)
            elif 'embedding' in name:
                embedding_params.append(param)
            else:
                other_params.append(param)
        
        self.optimizer = optim.AdamW([
            {'params': transformer_params, 'lr': self.config.learning_rate * 0.5},
            {'params': embedding_params, 'lr': self.config.learning_rate},
            {'params': other_params, 'lr': self.config.learning_rate}
        ], weight_decay=0.01)
        
        # Learning rate scheduler
        total_steps = self.config.num_epochs * len(self.train_loader)
        warmup_steps = int(0.1 * total_steps)
        
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        # Log model info
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        logger.info(f"Model initialized with {total_params:,} total parameters")
        logger.info(f"Trainable parameters: {trainable_params:,}")
        logger.info(f"Device: {self.device}")
    
    def prepare_batch(self, batch: Dict) -> Tuple[Dict, Dict]:
        """Prepare batch data for training"""
        # Move to device
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                batch[key] = value.to(self.device)
        
        # Prepare user features
        user_features = []
        for user_idx in batch['user_idx']:
            if user_idx.item() in self.dataset.user_features:
                user_features.append(self.dataset.user_features[user_idx.item()])
            else:
                user_features.append(torch.zeros(4))
        
        user_features = torch.stack(user_features).to(self.device)
        
        # Prepare item features for target items
        item_features = []
        for item_idx in batch['target_item']:
            if item_idx.item() in self.dataset.book_features:
                item_features.append(self.dataset.book_features[item_idx.item()])
            else:
                item_features.append(torch.zeros(6))
        
        item_features = torch.stack(item_features).to(self.device)
        
        # Prepare model inputs
        model_inputs = {
            'user_idx': batch['user_idx'],
            'input_items': batch['input_items'],
            'input_ratings': batch['input_ratings'],
            'target_items': batch['target_item'],
            'user_features': user_features,
            'item_features': item_features,
            'sequence_lengths': batch['sequence_length']
        }
        
        # Prepare targets
        targets = {
            'rating_target': batch['target_rating'].float()
        }
        
        return model_inputs, targets
    
    def train_epoch(self, train_loader: DataLoader, epoch: int) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        total_rating_loss = 0.0
        total_ranking_loss = 0.0
        total_contrastive_loss = 0.0
        num_batches = 0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}")
        
        for batch_idx, batch in enumerate(progress_bar):
            # Prepare batch
            model_inputs, targets = self.prepare_batch(batch)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(**model_inputs)
            
            # Calculate loss
            loss_dict = self.loss_fn(outputs, targets)
            
            # Backward pass
            loss_dict['total_loss'].backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Update weights
            self.optimizer.step()
            self.scheduler.step()
            
            # Accumulate losses
            total_loss += loss_dict['total_loss'].item()
            total_rating_loss += loss_dict['rating_loss'].item()
            total_ranking_loss += loss_dict['ranking_loss'].item()
            total_contrastive_loss += loss_dict['contrastive_loss'].item()
            num_batches += 1
            
            # Update progress bar
            progress_bar.set_postfix({
                'Loss': f"{loss_dict['total_loss'].item():.4f}",
                'LR': f"{self.scheduler.get_last_lr()[0]:.6f}"
            })
            
            # Log to tensorboard
            global_step = epoch * len(train_loader) + batch_idx
            self.writer.add_scalar('Train/Loss', loss_dict['total_loss'].item(), global_step)
            self.writer.add_scalar('Train/RatingLoss', loss_dict['rating_loss'].item(), global_step)
            self.writer.add_scalar('Train/LearningRate', self.scheduler.get_last_lr()[0], global_step)
        
        # Calculate average losses
        avg_losses = {
            'total_loss': total_loss / num_batches,
            'rating_loss': total_rating_loss / num_batches,
            'ranking_loss': total_ranking_loss / num_batches,
            'contrastive_loss': total_contrastive_loss / num_batches
        }
        
        return avg_losses
    
    def validate(self, val_loader: DataLoader, epoch: int) -> Dict[str, float]:
        """Validate the model"""
        self.model.eval()
        total_loss = 0.0
        total_rating_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                # Prepare batch
                model_inputs, targets = self.prepare_batch(batch)
                
                # Forward pass
                outputs = self.model(**model_inputs)
                
                # Calculate loss
                loss_dict = self.loss_fn(outputs, targets)
                
                # Accumulate losses
                total_loss += loss_dict['total_loss'].item()
                total_rating_loss += loss_dict['rating_loss'].item()
                num_batches += 1
        
        # Calculate average losses
        avg_losses = {
            'total_loss': total_loss / num_batches,
            'rating_loss': total_rating_loss / num_batches
        }
        
        # Log to tensorboard
        self.writer.add_scalar('Val/Loss', avg_losses['total_loss'], epoch)
        self.writer.add_scalar('Val/RatingLoss', avg_losses['rating_loss'], epoch)
        
        return avg_losses
    
    def save_checkpoint(self, epoch: int, val_loss: float, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_loss': val_loss,
            'config': self.config.__dict__,
            'num_users': self.num_users,
            'num_items': self.num_items
        }
        
        # Save regular checkpoint
        checkpoint_path = f"checkpoints/checkpoint_epoch_{epoch}.pt"
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = f"{self.model_save_dir}/best_model.pt"
            torch.save(checkpoint, best_path)
            logger.info(f"Saved best model with validation loss: {val_loss:.4f}")
        
        # Keep only last 3 checkpoints
        checkpoint_files = [f for f in os.listdir("checkpoints") if f.startswith("checkpoint_epoch_")]
        if len(checkpoint_files) > 3:
            checkpoint_files.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
            for old_checkpoint in checkpoint_files[:-3]:
                os.remove(f"checkpoints/{old_checkpoint}")
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader):
        """Complete training loop"""
        logger.info("Starting training...")
        
        for epoch in range(self.config.num_epochs):
            # Train epoch
            train_losses = self.train_epoch(train_loader, epoch)
            
            # Validate
            val_losses = self.validate(val_loader, epoch)
            
            # Log epoch results
            logger.info(f"Epoch {epoch+1}/{self.config.num_epochs}")
            logger.info(f"Train Loss: {train_losses['total_loss']:.4f}")
            logger.info(f"Val Loss: {val_losses['total_loss']:.4f}")
            
            # Save training history
            self.training_history.append({
                'epoch': epoch + 1,
                'train_loss': train_losses['total_loss'],
                'val_loss': val_losses['total_loss'],
                'train_rating_loss': train_losses['rating_loss'],
                'val_rating_loss': val_losses['rating_loss']
            })
            
            # Check for best model
            is_best = val_losses['total_loss'] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_losses['total_loss']
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            # Save checkpoint
            self.save_checkpoint(epoch, val_losses['total_loss'], is_best)
            
            # Early stopping
            if self.patience_counter >= 5:
                logger.info("Early stopping triggered")
                break
        
        # Save final training history
        with open(f"{self.model_save_dir}/training_history.json", 'w') as f:
            json.dump(self.training_history, f, indent=2)
        
        logger.info("Training completed!")
    
    def run_training_pipeline(self, data_path: str = "data/processed/"):
        """Run the complete training pipeline"""
        logger.info("=" * 50)
        logger.info("TRANSFORMER RECOMMENDATION SYSTEM TRAINING")
        logger.info("=" * 50)
        
        # Load data
        self.train_loader, self.val_loader, self.test_loader = self.load_data(data_path)
        
        # Initialize model
        self.initialize_model()
        
        # Train model
        self.train(self.train_loader, self.val_loader)
        
        # Save final model info
        model_info = {
            'config': self.config.__dict__,
            'num_users': self.num_users,
            'num_items': self.num_items,
            'best_val_loss': self.best_val_loss,
            'total_epochs': len(self.training_history),
            'model_parameters': sum(p.numel() for p in self.model.parameters()),
            'dataset_info': {
                'train_size': len(self.train_loader.dataset),
                'val_size': len(self.val_loader.dataset),
                'test_size': len(self.test_loader.dataset)
            }
        }
        
        with open(f"{self.model_save_dir}/model_info.json", 'w') as f:
            json.dump(model_info, f, indent=2)
        
        logger.info(f"Training pipeline completed. Best validation loss: {self.best_val_loss:.4f}")
        logger.info(f"Model saved to: {self.model_save_dir}")
        
        return self.test_loader


def main():
    """Main training function"""
    # Configuration
    config = RecommendationConfig(
        hidden_size=512,
        num_attention_heads=8,
        num_hidden_layers=4,
        max_sequence_length=50,
        batch_size=32,
        learning_rate=1e-4,
        num_epochs=20
    )
    
    # Initialize trainer
    trainer = RecommendationTrainer(config)
    
    # Run training
    test_loader = trainer.run_training_pipeline()
    
    return trainer, test_loader


if __name__ == "__main__":
    trainer, test_loader = main()
