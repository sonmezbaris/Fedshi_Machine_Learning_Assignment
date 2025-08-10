# 🤖 AI-Powered Real-time Recommendation System

A state-of-the-art recommendation system built with Hugging Face Transformers that provides real-time personalized book recommendations using deep learning and multi-modal features.

## 🎯 Project Overview

This project implements a sophisticated recommendation system that combines:
- **Transformer Architecture**: Leveraging BERT-based models for sequential pattern learning
- **Multi-modal Learning**: Integrating user demographics, item content, and interaction history
- **Real-time Inference**: Fast API endpoints with caching and batch processing
- **Comprehensive Evaluation**: Multiple metrics including NDCG, Hit Rate, and diversity measures

## 🏗️ System Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Data Layer    │    │   Model Layer    │    │ Inference Layer │
├─────────────────┤    ├──────────────────┤    ├─────────────────┤
│ • Raw CSV Data  │───▶│ • Transformer    │───▶│ • Real-time API │
│ • Preprocessing │    │ • Multi-modal    │    │ • Batch Process │
│ • Feature Eng.  │    │ • Loss Functions │    │ • Caching       │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

### Key Components

1. **Data Preprocessing** (`data_preprocessing.py`)
   - Handles missing values and outliers
   - Creates user/item embeddings
   - Generates sequential interaction data

2. **Model Architecture** (`model_architecture.py`)
   - Multi-modal transformer with attention mechanisms
   - Combines user demographics, item features, and sequence patterns
   - Supports both rating prediction and ranking tasks

3. **Training Pipeline** (`training_pipeline.py`)
   - Multi-objective learning with weighted loss functions
   - Advanced optimization with learning rate scheduling
   - Validation and early stopping

4. **Evaluation System** (`evaluation_metrics.py`)
   - Comprehensive metrics: NDCG, Hit Rate, MAP, MRR
   - Diversity and coverage analysis
   - Business metrics and visualizations

5. **Inference System** (`inference_system.py`)
   - Real-time recommendation API
   - Caching for performance optimization
   - Cold start handling for new users

## 📋 Requirements

### System Requirements
- Python 3.8+
- CUDA-compatible GPU (recommended) or CPU
- 8GB+ RAM
- 10GB+ free disk space

### Dependencies
```bash
torch>=2.0.0
transformers>=4.21.0
pandas>=1.5.0
numpy>=1.24.0
scikit-learn>=1.3.0
matplotlib>=3.6.0
seaborn>=0.12.0
flask>=2.3.0
redis>=4.5.0 (optional)
tensorboard>=2.13.0
tqdm>=4.65.0
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd ai-recommendation-system

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Preparation

Place your data files in the `data/` directory:
- `Books.csv` - Book metadata
- `Users.csv` - User demographics  
- `Ratings.csv` - User-item interactions

```bash
# Run data preprocessing
python data_preprocessing.py
```

This will:
- ✅ Fill missing age values with mean (34.75 years)
- ✅ Clean and standardize all data
- ✅ Create feature engineering
- ✅ Generate processed datasets in `data/processed/`

### 3. Model Training

```bash
# Train the recommendation model
python training_pipeline.py
```

Training features:
- **Multi-objective loss**: Rating prediction + Ranking + Contrastive learning
- **Advanced optimization**: AdamW with learning rate scheduling
- **Early stopping**: Prevents overfitting
- **Checkpointing**: Saves best model automatically

### 4. Model Evaluation

```bash
# Evaluate model performance
python -c "
from training_pipeline import main
from evaluation_metrics import RecommendationEvaluator
import torch

# Load trained model and test data
trainer, test_loader = main()

# Evaluate model
evaluator = RecommendationEvaluator()
metrics = evaluator.evaluate_model(
    trainer.model, 
    test_loader, 
    trainer.dataset, 
    trainer.device
)

# Print comprehensive report
evaluator.print_metrics_report(metrics)
evaluator.save_metrics_report(metrics, 'models/evaluation_report.txt')
"
```

### 5. Real-time Inference

```bash
# Start the recommendation API server
python inference_system.py
```

The API will be available at `http://localhost:5000`

## 🔧 API Usage

### Get Recommendations

```bash
curl -X POST http://localhost:5000/recommend \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": 123,
    "k": 10,
    "exclude_seen": true
  }'
```

**Response:**
```json
{
  "recommendations": [
    {"item_id": 456, "score": 0.95, "reason": "collaborative_filtering"},
    {"item_id": 789, "score": 0.87, "reason": "content_based"}
  ],
  "processing_time": 0.023,
  "from_cache": false
}
```

### Cold Start Recommendations

```bash
curl -X POST http://localhost:5000/recommend \
  -H "Content-Type: application/json" \
  -d '{
    "user_features": {"age_group": "26-35", "location": "USA"},
    "k": 5
  }'
```

### Batch Recommendations

```bash
curl -X POST http://localhost:5000/batch_recommend \
  -H "Content-Type: application/json" \
  -d '{
    "requests": [
      {"user_id": 123, "k": 5},
      {"user_id": 456, "k": 10}
    ]
  }'
```

### Similar Items

```bash
curl -X POST http://localhost:5000/similar \
  -H "Content-Type: application/json" \
  -d '{
    "item_id": 789,
    "k": 5
  }'
```

## 🧠 Model Architecture Details

### Multi-Modal Transformer Design

Our recommendation system uses a sophisticated multi-modal transformer architecture:

```python
class MultiModalTransformerRecommender(nn.Module):
    """
    Architecture Components:
    1. User Embeddings: Demographics + Interaction patterns
    2. Item Embeddings: Content features + Popularity metrics  
    3. Sequence Modeling: BERT-based transformer for temporal patterns
    4. Multi-head Attention: Fusion of different modalities
    5. Prediction Heads: Rating prediction + Ranking scores
    """
```

#### Key Features:
- **Sequential Learning**: Captures temporal patterns in user behavior
- **Multi-modal Fusion**: Combines text, numerical, and categorical features
- **Attention Mechanisms**: Learns feature importance automatically
- **Scalable Design**: Handles millions of users and items efficiently

### Loss Function Explanation

Our model uses a **multi-objective loss function** that optimizes three complementary objectives:

#### 1. Rating Prediction Loss (Huber Loss)
```python
rating_loss = F.huber_loss(predicted_ratings, true_ratings, delta=1.0)
```
- **Purpose**: Accurate rating prediction (1-10 scale)
- **Benefits**: Robust to outliers, smooth gradients
- **Weight**: 1.0 (primary objective)

#### 2. Ranking Loss (Bayesian Personalized Ranking)
```python
ranking_loss = -F.logsigmoid(positive_scores - negative_scores).mean()
```
- **Purpose**: Learn relative preferences between items
- **Benefits**: Optimizes recommendation ranking directly
- **Weight**: 0.5 (secondary objective)

#### 3. Contrastive Loss (Representation Learning)
```python
contrastive_loss = 1.0 - F.cosine_similarity(user_repr, item_repr).mean()
```
- **Purpose**: Learn meaningful user-item representations
- **Benefits**: Improves cold start performance
- **Weight**: 0.3 (regularization)

#### Combined Loss:
```python
total_loss = (1.0 * rating_loss + 
              0.5 * ranking_loss + 
              0.3 * contrastive_loss)
```

This multi-objective approach ensures the model learns both explicit preferences (ratings) and implicit preferences (rankings) while maintaining good representation quality.

## 📊 Performance Metrics

Our evaluation framework includes comprehensive metrics across different aspects:

### Ranking Metrics
- **NDCG@k**: Normalized Discounted Cumulative Gain
- **Hit Rate@k**: Percentage of users with at least one relevant item in top-k
- **MAP@k**: Mean Average Precision
- **MRR@k**: Mean Reciprocal Rank
- **Precision@k / Recall@k**: Standard information retrieval metrics

### Rating Prediction Metrics  
- **RMSE**: Root Mean Square Error
- **MAE**: Mean Absolute Error
- **R²**: Coefficient of determination

### Business Metrics
- **Coverage**: Percentage of items recommended
- **Diversity**: Intra-list diversity of recommendations
- **Novelty**: Average item novelty (inverse popularity)

### Expected Performance Ranges

Based on the book recommendation domain:

| Metric | Good | Excellent | Our Target |
|--------|------|-----------|------------|
| NDCG@10 | 0.15-0.25 | 0.25+ | 0.20+ |
| Hit Rate@10 | 0.20-0.35 | 0.35+ | 0.30+ |
| MAP@10 | 0.10-0.20 | 0.20+ | 0.15+ |
| RMSE | 1.0-1.5 | <1.0 | <1.2 |
| Coverage | 0.10-0.20 | 0.20+ | 0.15+ |

## 🔧 Configuration

### Model Configuration

```python
# config.py
config = RecommendationConfig(
    # Architecture
    hidden_size=768,           # Transformer hidden dimension
    num_attention_heads=12,    # Multi-head attention heads
    num_hidden_layers=6,       # Transformer layers
    max_sequence_length=50,    # Max interaction history
    
    # Training
    learning_rate=2e-4,        # Learning rate
    batch_size=64,             # Training batch size
    num_epochs=20,             # Maximum epochs
    
    # Loss weights
    rating_loss_weight=1.0,    # Rating prediction weight
    ranking_loss_weight=0.5,   # Ranking loss weight
    contrastive_loss_weight=0.3 # Contrastive loss weight
)
```

### Inference Configuration

```python
# inference_config.py
inference_config = InferenceConfig(
    model_path="models/best_model.pt",
    device="auto",             # "auto", "cpu", "cuda"
    batch_size=32,             # Inference batch size
    cache_ttl=3600,           # Cache duration (seconds)
    enable_redis=False,        # Use Redis for caching
    api_port=5000             # API server port
)
```

## 🐛 Troubleshooting

### Common Issues

#### 1. CUDA Out of Memory
```bash
# Reduce batch size in config
config.batch_size = 16  # Default: 64

# Or use CPU
config.device = "cpu"
```

#### 2. Data Loading Issues
```bash
# Check data file paths
ls data/
# Should contain: Books.csv, Users.csv, Ratings.csv

# Check data format
head data/Users.csv
# Should have columns: User-ID, Location, Age
```

#### 3. Model Loading Errors
```bash
# Ensure model file exists
ls models/best_model.pt

# Check model compatibility
python -c "import torch; print(torch.load('models/best_model.pt', map_location='cpu').keys())"
```

#### 4. API Connection Issues
```bash
# Check if port is available
netstat -an | grep 5000

# Test API health
curl http://localhost:5000/health
```

### Performance Optimization

#### 1. Training Speed
- Use GPU if available
- Increase batch size (if memory allows)
- Reduce sequence length for faster training
- Use mixed precision training

#### 2. Inference Speed
- Enable caching (`enable_cache=True`)
- Use batch processing for multiple requests
- Consider Redis for distributed caching
- Precompute popular recommendations

#### 3. Memory Usage
- Reduce model dimensions
- Use gradient checkpointing
- Clear cache periodically
- Monitor memory usage

## 📈 Deployment

### Production Deployment

#### 1. Docker Deployment

```dockerfile
# Dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 5000

CMD ["python", "inference_system.py"]
```

```bash
# Build and run
docker build -t recommendation-system .
docker run -p 5000:5000 recommendation-system
```

#### 2. Kubernetes Deployment

```yaml
# k8s-deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: recommendation-api
spec:
  replicas: 3
  selector:
    matchLabels:
      app: recommendation-api
  template:
    metadata:
      labels:
        app: recommendation-api
    spec:
      containers:
      - name: api
        image: recommendation-system:latest
        ports:
        - containerPort: 5000
        resources:
          requests:
            memory: "2Gi"
            cpu: "500m"
          limits:
            memory: "4Gi" 
            cpu: "1000m"
```

#### 3. Load Balancing

```nginx
# nginx.conf
upstream recommendation_backend {
    server localhost:5000;
    server localhost:5001;
    server localhost:5002;
}

server {
    listen 80;
    location / {
        proxy_pass http://recommendation_backend;
    }
}
```

### Monitoring

#### 1. Metrics Collection
- API response times
- Cache hit rates
- Model prediction accuracy
- System resource usage

#### 2. Logging
```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/recommendation.log'),
        logging.StreamHandler()
    ]
)
```

#### 3. Health Checks
```bash
# Health endpoint
curl http://localhost:5000/health

# Response:
{
  "status": "healthy",
  "timestamp": "2024-01-01T12:00:00",
  "device": "cuda:0"
}
```

## 🤝 Contributing

### Development Setup

```bash
# Clone repository
git clone <repository-url>
cd ai-recommendation-system

# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
python -m pytest tests/

# Code formatting
black .
isort .

# Type checking
mypy .
```

### Code Structure

```
ai-recommendation-system/
├── data/                          # Data files
│   ├── raw/                      # Original CSV files
│   └── processed/                # Cleaned data
├── models/                       # Saved models
├── logs/                         # Training logs
├── tests/                        # Unit tests
├── requirements.txt              # Dependencies
├── data_preprocessing.py         # Data cleaning
├── model_architecture.py         # Model definition
├── training_pipeline.py          # Training logic
├── evaluation_metrics.py         # Evaluation framework
├── inference_system.py           # Real-time inference
└── README.md                     # This file
```

## 📚 References

### Academic Papers
1. "Attention Is All You Need" - Transformer architecture
2. "BERT4Rec: Sequential Recommendation with BERT" - Sequential recommendations
3. "Neural Collaborative Filtering" - Deep learning for recommendations

### Technical Resources
- [Hugging Face Transformers Documentation](https://huggingface.co/docs/transformers)
- [PyTorch Recommendation Tutorials](https://pytorch.org/tutorials/intermediate/recommendation_tutorial.html)
- [RecSys Conference Papers](https://recsys.acm.org/)

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Hugging Face for transformer implementations
- PyTorch team for the deep learning framework
- Book-Crossing dataset for training data
- Open source community for various tools and libraries

---

**Built with ❤️ for the AI/ML community**

For questions, issues, or contributions, please open an issue or submit a pull request.
