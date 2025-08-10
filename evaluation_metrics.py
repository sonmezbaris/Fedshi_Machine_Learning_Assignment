#!/usr/bin/env python3
"""
Evaluation Metrics for Recommendation System

This module implements comprehensive evaluation metrics for recommendation systems:
- Ranking metrics: NDCG, MAP, MRR, Hit Rate
- Rating prediction metrics: RMSE, MAE, R²
- Coverage and diversity metrics
- Business metrics: Precision, Recall, F1
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Dict, List, Tuple, Optional
import logging
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

logger = logging.getLogger(__name__)


class RecommendationEvaluator:
    """Comprehensive evaluation for recommendation systems"""
    
    def __init__(self, k_values: List[int] = [1, 5, 10, 20]):
        self.k_values = k_values
        self.metrics_history = []
        
    def dcg_at_k(self, relevance_scores: np.ndarray, k: int) -> float:
        """Calculate Discounted Cumulative Gain at k"""
        relevance_scores = relevance_scores[:k]
        if len(relevance_scores) == 0:
            return 0.0
        
        dcg = relevance_scores[0]
        for i in range(1, len(relevance_scores)):
            dcg += relevance_scores[i] / np.log2(i + 1)
        
        return dcg
    
    def ndcg_at_k(self, relevance_scores: np.ndarray, ideal_scores: np.ndarray, k: int) -> float:
        """Calculate Normalized Discounted Cumulative Gain at k"""
        dcg = self.dcg_at_k(relevance_scores, k)
        idcg = self.dcg_at_k(ideal_scores, k)
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg
    
    def hit_rate_at_k(self, predictions: List[List[int]], 
                      ground_truth: List[List[int]], k: int) -> float:
        """Calculate Hit Rate at k"""
        hits = 0
        total = 0
        
        for pred, true in zip(predictions, ground_truth):
            if len(true) > 0:
                top_k_pred = pred[:k]
                hit = len(set(top_k_pred) & set(true)) > 0
                hits += hit
                total += 1
        
        return hits / total if total > 0 else 0.0
    
    def precision_at_k(self, predictions: List[List[int]], 
                       ground_truth: List[List[int]], k: int) -> float:
        """Calculate Precision at k"""
        precisions = []
        
        for pred, true in zip(predictions, ground_truth):
            if len(true) > 0 and len(pred) > 0:
                top_k_pred = pred[:k]
                precision = len(set(top_k_pred) & set(true)) / len(top_k_pred)
                precisions.append(precision)
        
        return np.mean(precisions) if precisions else 0.0
    
    def recall_at_k(self, predictions: List[List[int]], 
                    ground_truth: List[List[int]], k: int) -> float:
        """Calculate Recall at k"""
        recalls = []
        
        for pred, true in zip(predictions, ground_truth):
            if len(true) > 0:
                top_k_pred = pred[:k]
                recall = len(set(top_k_pred) & set(true)) / len(true)
                recalls.append(recall)
        
        return np.mean(recalls) if recalls else 0.0
    
    def f1_at_k(self, predictions: List[List[int]], 
                ground_truth: List[List[int]], k: int) -> float:
        """Calculate F1 score at k"""
        precision = self.precision_at_k(predictions, ground_truth, k)
        recall = self.recall_at_k(predictions, ground_truth, k)
        
        if precision + recall == 0:
            return 0.0
        
        return 2 * (precision * recall) / (precision + recall)
    
    def map_at_k(self, predictions: List[List[int]], 
                 ground_truth: List[List[int]], k: int) -> float:
        """Calculate Mean Average Precision at k"""
        average_precisions = []
        
        for pred, true in zip(predictions, ground_truth):
            if len(true) > 0:
                top_k_pred = pred[:k]
                
                if len(top_k_pred) == 0:
                    average_precisions.append(0.0)
                    continue
                
                score = 0.0
                num_hits = 0.0
                
                for i, item in enumerate(top_k_pred):
                    if item in true:
                        num_hits += 1.0
                        score += num_hits / (i + 1.0)
                
                average_precisions.append(score / min(len(true), k))
        
        return np.mean(average_precisions) if average_precisions else 0.0
    
    def mrr_at_k(self, predictions: List[List[int]], 
                 ground_truth: List[List[int]], k: int) -> float:
        """Calculate Mean Reciprocal Rank at k"""
        reciprocal_ranks = []
        
        for pred, true in zip(predictions, ground_truth):
            if len(true) > 0:
                top_k_pred = pred[:k]
                
                for i, item in enumerate(top_k_pred):
                    if item in true:
                        reciprocal_ranks.append(1.0 / (i + 1))
                        break
                else:
                    reciprocal_ranks.append(0.0)
        
        return np.mean(reciprocal_ranks) if reciprocal_ranks else 0.0
    
    def coverage(self, predictions: List[List[int]], total_items: int) -> float:
        """Calculate item coverage"""
        recommended_items = set()
        for pred in predictions:
            recommended_items.update(pred)
        
        return len(recommended_items) / total_items
    
    def diversity(self, predictions: List[List[int]], 
                  item_features: Optional[Dict[int, np.ndarray]] = None) -> float:
        """Calculate recommendation diversity"""
        if item_features is None:
            # Calculate based on item overlap
            all_pairs = []
            for pred in predictions:
                for i in range(len(pred)):
                    for j in range(i + 1, len(pred)):
                        all_pairs.append((pred[i], pred[j]))
            
            if not all_pairs:
                return 0.0
            
            unique_pairs = len(set(all_pairs))
            return unique_pairs / len(all_pairs)
        else:
            # Calculate based on feature similarity
            similarities = []
            for pred in predictions:
                if len(pred) > 1:
                    pred_similarities = []
                    for i in range(len(pred)):
                        for j in range(i + 1, len(pred)):
                            if pred[i] in item_features and pred[j] in item_features:
                                feat_i = item_features[pred[i]]
                                feat_j = item_features[pred[j]]
                                sim = np.dot(feat_i, feat_j) / (np.linalg.norm(feat_i) * np.linalg.norm(feat_j))
                                pred_similarities.append(sim)
                    
                    if pred_similarities:
                        similarities.extend(pred_similarities)
            
            return 1.0 - np.mean(similarities) if similarities else 0.0
    
    def novelty(self, predictions: List[List[int]], 
                item_popularity: Dict[int, float]) -> float:
        """Calculate recommendation novelty (inverse popularity)"""
        novelties = []
        
        for pred in predictions:
            pred_novelties = []
            for item in pred:
                if item in item_popularity:
                    # Novelty = -log2(popularity)
                    novelty = -np.log2(item_popularity[item] + 1e-10)
                    pred_novelties.append(novelty)
            
            if pred_novelties:
                novelties.append(np.mean(pred_novelties))
        
        return np.mean(novelties) if novelties else 0.0
    
    def calculate_rating_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate rating prediction metrics"""
        # Filter out zero ratings for rating prediction metrics
        mask = y_true > 0
        y_true_filtered = y_true[mask]
        y_pred_filtered = y_pred[mask]
        
        if len(y_true_filtered) == 0:
            return {
                'rmse': float('inf'),
                'mae': float('inf'),
                'r2': 0.0
            }
        
        rmse = np.sqrt(mean_squared_error(y_true_filtered, y_pred_filtered))
        mae = mean_absolute_error(y_true_filtered, y_pred_filtered)
        r2 = r2_score(y_true_filtered, y_pred_filtered)
        
        return {
            'rmse': rmse,
            'mae': mae,
            'r2': r2
        }
    
    def calculate_ranking_metrics(self, 
                                predictions: List[List[int]], 
                                ground_truth: List[List[int]],
                                relevance_scores: Optional[List[List[float]]] = None) -> Dict[str, Dict[int, float]]:
        """Calculate all ranking metrics for different k values"""
        metrics = {}
        
        for k in self.k_values:
            metrics[k] = {
                'hit_rate': self.hit_rate_at_k(predictions, ground_truth, k),
                'precision': self.precision_at_k(predictions, ground_truth, k),
                'recall': self.recall_at_k(predictions, ground_truth, k),
                'f1': self.f1_at_k(predictions, ground_truth, k),
                'map': self.map_at_k(predictions, ground_truth, k),
                'mrr': self.mrr_at_k(predictions, ground_truth, k)
            }
            
            # Calculate NDCG if relevance scores are provided
            if relevance_scores is not None:
                ndcg_scores = []
                for pred, true, rel_scores in zip(predictions, ground_truth, relevance_scores):
                    if len(true) > 0 and len(rel_scores) > 0:
                        # Create relevance vector for predictions
                        pred_relevance = []
                        for item in pred[:k]:
                            if item in true:
                                idx = true.index(item)
                                pred_relevance.append(rel_scores[idx] if idx < len(rel_scores) else 1.0)
                            else:
                                pred_relevance.append(0.0)
                        
                        # Create ideal relevance vector
                        ideal_relevance = sorted(rel_scores, reverse=True)[:k]
                        
                        ndcg = self.ndcg_at_k(np.array(pred_relevance), np.array(ideal_relevance), k)
                        ndcg_scores.append(ndcg)
                
                metrics[k]['ndcg'] = np.mean(ndcg_scores) if ndcg_scores else 0.0
        
        return metrics
    
    def evaluate_model(self, 
                      model: nn.Module,
                      test_loader,
                      dataset,
                      device: torch.device) -> Dict[str, float]:
        """Comprehensive model evaluation"""
        logger.info("Starting comprehensive model evaluation...")
        
        model.eval()
        all_predictions = []
        all_ground_truth = []
        all_rating_predictions = []
        all_rating_targets = []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Evaluating"):
                # Prepare batch (same as in training)
                user_features = []
                for user_idx in batch['user_idx']:
                    if user_idx.item() in dataset.user_features:
                        user_features.append(dataset.user_features[user_idx.item()])
                    else:
                        user_features.append(torch.zeros(4))
                
                user_features = torch.stack(user_features).to(device)
                
                item_features = []
                for item_idx in batch['target_item']:
                    if item_idx.item() in dataset.book_features:
                        item_features.append(dataset.book_features[item_idx.item()])
                    else:
                        item_features.append(torch.zeros(6))
                
                item_features = torch.stack(item_features).to(device)
                
                # Get model predictions
                outputs = model(
                    batch['user_idx'].to(device),
                    batch['input_items'].to(device),
                    batch['input_ratings'].to(device),
                    batch['target_item'].to(device),
                    user_features,
                    item_features,
                    batch['sequence_length']
                )
                
                # Collect rating predictions
                all_rating_predictions.extend(outputs['rating_prediction'].cpu().numpy())
                all_rating_targets.extend(batch['target_rating'].numpy())
                
                # Generate top-k recommendations for ranking metrics
                batch_size = batch['user_idx'].size(0)
                for i in range(batch_size):
                    user_idx = batch['user_idx'][i]
                    user_history = batch['input_items'][i:i+1]
                    user_ratings = batch['input_ratings'][i:i+1]
                    
                    # Get candidate items (sample for efficiency)
                    all_items = list(dataset.item_to_idx.values())
                    candidate_items = torch.tensor(
                        np.random.choice(all_items, size=min(1000, len(all_items)), replace=False)
                    ).unsqueeze(0).to(device)
                    
                    # Get top-k predictions
                    top_items, top_scores = model.predict_top_k(
                        user_idx.unsqueeze(0).to(device),
                        user_history.to(device),
                        user_ratings.to(device),
                        candidate_items,
                        k=max(self.k_values)
                    )
                    
                    all_predictions.append(top_items[0].cpu().numpy().tolist())
                    
                    # Ground truth: items the user actually interacted with
                    user_id = dataset.idx_to_user[user_idx.item()]
                    user_interactions = dataset.interactions[
                        dataset.interactions['User-ID'] == user_id
                    ]['ISBN'].tolist()
                    
                    ground_truth_items = [
                        dataset.item_to_idx[isbn] for isbn in user_interactions 
                        if isbn in dataset.item_to_idx
                    ]
                    all_ground_truth.append(ground_truth_items)
        
        # Calculate rating prediction metrics
        rating_metrics = self.calculate_rating_metrics(
            np.array(all_rating_targets), 
            np.array(all_rating_predictions)
        )
        
        # Calculate ranking metrics
        ranking_metrics = self.calculate_ranking_metrics(all_predictions, all_ground_truth)
        
        # Calculate coverage and diversity
        total_items = len(dataset.item_to_idx)
        coverage_score = self.coverage(all_predictions, total_items)
        diversity_score = self.diversity(all_predictions)
        
        # Calculate novelty
        item_popularity = {}
        for item_idx in dataset.item_to_idx.values():
            isbn = dataset.idx_to_item[item_idx]
            item_data = dataset.books[dataset.books['ISBN'] == isbn]
            if not item_data.empty:
                popularity = item_data.iloc[0]['Rating_Count'] / dataset.interactions.shape[0]
                item_popularity[item_idx] = popularity
        
        novelty_score = self.novelty(all_predictions, item_popularity)
        
        # Compile all metrics
        all_metrics = {
            'rating_rmse': rating_metrics['rmse'],
            'rating_mae': rating_metrics['mae'],
            'rating_r2': rating_metrics['r2'],
            'coverage': coverage_score,
            'diversity': diversity_score,
            'novelty': novelty_score
        }
        
        # Add ranking metrics
        for k in self.k_values:
            for metric_name, value in ranking_metrics[k].items():
                all_metrics[f'{metric_name}@{k}'] = value
        
        # Store metrics history
        self.metrics_history.append(all_metrics)
        
        logger.info("Evaluation completed!")
        return all_metrics
    
    def print_metrics_report(self, metrics: Dict[str, float]):
        """Print a formatted metrics report"""
        print("\n" + "="*60)
        print("RECOMMENDATION SYSTEM EVALUATION REPORT")
        print("="*60)
        
        print("\nRATING PREDICTION METRICS:")
        print(f"RMSE: {metrics['rating_rmse']:.4f}")
        print(f"MAE:  {metrics['rating_mae']:.4f}")
        print(f"R²:   {metrics['rating_r2']:.4f}")
        
        print("\nRANKING METRICS:")
        for k in self.k_values:
            print(f"\nTop-{k} Recommendations:")
            print(f"  Hit Rate:  {metrics[f'hit_rate@{k}']:.4f}")
            print(f"  Precision: {metrics[f'precision@{k}']:.4f}")
            print(f"  Recall:    {metrics[f'recall@{k}']:.4f}")
            print(f"  F1-Score:  {metrics[f'f1@{k}']:.4f}")
            print(f"  MAP:       {metrics[f'map@{k}']:.4f}")
            print(f"  MRR:       {metrics[f'mrr@{k}']:.4f}")
            if f'ndcg@{k}' in metrics:
                print(f"  NDCG:      {metrics[f'ndcg@{k}']:.4f}")
        
        print("\nDIVERSITY & COVERAGE METRICS:")
        print(f"Coverage: {metrics['coverage']:.4f}")
        print(f"Diversity: {metrics['diversity']:.4f}")
        print(f"Novelty: {metrics['novelty']:.4f}")
        
        print("\n" + "="*60)
    
    def save_metrics_report(self, metrics: Dict[str, float], save_path: str):
        """Save metrics to file"""
        with open(save_path, 'w') as f:
            f.write("RECOMMENDATION SYSTEM EVALUATION REPORT\n")
            f.write("="*50 + "\n\n")
            
            f.write("RATING PREDICTION METRICS:\n")
            f.write(f"RMSE: {metrics['rating_rmse']:.4f}\n")
            f.write(f"MAE:  {metrics['rating_mae']:.4f}\n")
            f.write(f"R²:   {metrics['rating_r2']:.4f}\n\n")
            
            f.write("RANKING METRICS:\n")
            for k in self.k_values:
                f.write(f"\nTop-{k} Recommendations:\n")
                f.write(f"  Hit Rate:  {metrics[f'hit_rate@{k}']:.4f}\n")
                f.write(f"  Precision: {metrics[f'precision@{k}']:.4f}\n")
                f.write(f"  Recall:    {metrics[f'recall@{k}']:.4f}\n")
                f.write(f"  F1-Score:  {metrics[f'f1@{k}']:.4f}\n")
                f.write(f"  MAP:       {metrics[f'map@{k}']:.4f}\n")
                f.write(f"  MRR:       {metrics[f'mrr@{k}']:.4f}\n")
                if f'ndcg@{k}' in metrics:
                    f.write(f"  NDCG:      {metrics[f'ndcg@{k}']:.4f}\n")
            
            f.write(f"\nDIVERSITY & COVERAGE METRICS:\n")
            f.write(f"Coverage: {metrics['coverage']:.4f}\n")
            f.write(f"Diversity: {metrics['diversity']:.4f}\n")
            f.write(f"Novelty: {metrics['novelty']:.4f}\n")
    
    def plot_metrics_comparison(self, save_path: Optional[str] = None):
        """Plot metrics comparison across different runs"""
        if not self.metrics_history:
            logger.warning("No metrics history available for plotting")
            return
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Recommendation System Metrics Comparison', fontsize=16)
        
        # Plot 1: Rating prediction metrics
        rating_metrics = ['rating_rmse', 'rating_mae', 'rating_r2']
        for i, metric in enumerate(rating_metrics):
            values = [m[metric] for m in self.metrics_history]
            axes[0, 0].plot(values, label=metric, marker='o')
        axes[0, 0].set_title('Rating Prediction Metrics')
        axes[0, 0].set_xlabel('Run')
        axes[0, 0].set_ylabel('Value')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Plot 2: Hit Rate at different k
        for k in self.k_values:
            values = [m[f'hit_rate@{k}'] for m in self.metrics_history]
            axes[0, 1].plot(values, label=f'Hit Rate@{k}', marker='o')
        axes[0, 1].set_title('Hit Rate at Different k')
        axes[0, 1].set_xlabel('Run')
        axes[0, 1].set_ylabel('Hit Rate')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Plot 3: Precision and Recall at k=10
        precision_values = [m['precision@10'] for m in self.metrics_history]
        recall_values = [m['recall@10'] for m in self.metrics_history]
        axes[1, 0].plot(precision_values, label='Precision@10', marker='o')
        axes[1, 0].plot(recall_values, label='Recall@10', marker='s')
        axes[1, 0].set_title('Precision and Recall @10')
        axes[1, 0].set_xlabel('Run')
        axes[1, 0].set_ylabel('Value')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Plot 4: Diversity metrics
        diversity_metrics = ['coverage', 'diversity', 'novelty']
        for metric in diversity_metrics:
            values = [m[metric] for m in self.metrics_history]
            axes[1, 1].plot(values, label=metric, marker='o')
        axes[1, 1].set_title('Diversity Metrics')
        axes[1, 1].set_xlabel('Run')
        axes[1, 1].set_ylabel('Value')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Metrics plot saved to {save_path}")
        
        plt.show()


if __name__ == "__main__":
    # Example usage
    evaluator = RecommendationEvaluator()
    
    # Test with dummy data
    predictions = [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [1, 3, 5, 7, 9]]
    ground_truth = [[1, 2], [7, 8], [1, 5]]
    
    metrics = evaluator.calculate_ranking_metrics(predictions, ground_truth)
    print("Test ranking metrics:", metrics)
