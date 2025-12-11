# Customer Behavior Model

A machine learning project for predicting customer behavior using transaction data. The project includes data processing, model training, online updates, and MLOps components.

## Project Structure

```
customer_behavior_model/
├── data/
│   ├── raw/              # Raw data and SQLite database
│   ├── processed/        # Processed data
│   └── features/         # Feature store
├── models/              # Trained models and artifacts
├── src/
│   ├── __init__.py
│   ├── config.py        # Configuration settings
│   ├── data_loader.py   # Data loading utilities
│   ├── feature_engineering.py  # Feature extraction
│   ├── model.py         # Model architecture and training
│   ├── training_pipeline.py    # Full training pipeline
│   └── online_update.py # Real-time model updates
├── pipeline/
│   └── scheduler.py     # Pipeline orchestration
├── mlops/
│   └── mlflow_tracking.py  # MLflow integration
├── tests/              # Unit tests
├── requirements.txt    # Project dependencies
└── README.md          # Project documentation
```

## Setup

1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Initialize the database:
```bash
python -m src.data_loader
```

## Usage

### Training Pipeline

Run the full training pipeline:
```bash
python -m src.training_pipeline
```

This will:
- Load and preprocess data
- Train the model
- Generate evaluation metrics
- Save model artifacts

### Online Updates

Start the online update service:
```bash
python -m src.online_update
```

This will:
- Monitor for new data
- Update model incrementally
- Maintain model versions
- Handle feature caching

### Pipeline Orchestration

Start the scheduler:
```bash
python -m pipeline.scheduler
```

The scheduler will:
- Run weekly full training
- Perform hourly online updates
- Conduct daily model evaluation
- Manage job persistence

### MLflow Tracking

The project uses MLflow for experiment tracking and model management. MLflow helps track experiments, manage models, and monitor model performance over time.

#### MLflow Components

1. **Tracking Server**
   - SQLite backend for experiment tracking
   - Model registry for versioning
   - Artifact storage for model files and plots

2. **Experiment Management**
   - Track multiple experiments
   - Compare different model versions
   - Monitor performance metrics
   - Store model artifacts

3. **Model Registry**
   - Version control for models
   - Model lifecycle management
   - Stage transitions (Staging → Production)
   - Model performance tracking

#### Setup and Usage

1. Start MLflow UI:
```bash
# Start the MLflow tracking server
mlflow ui --backend-store-uri sqlite:///mlops/mlflow.db \
          --default-artifact-root ./mlops/artifacts \
          --host 0.0.0.0 \
          --port 5000
```

2. Access the UI:
   - Open `http://localhost:5000` in your browser
   - View experiments, runs, and models
   - Compare metrics across runs
   - Download model artifacts

3. Track experiments:
```python
from mlops.mlflow_tracking import MLflowTracker

# Initialize tracker
tracker = MLflowTracker()

# Start a run
with tracker.start_run(run_name="training_run") as run:
    # Log parameters
    tracker.log_training_params()
    
    # Train and evaluate model
    model = train_model(X_train, y_train)
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)
    
    # Log metrics and model
    tracker.log_evaluation_metrics(y_test, y_pred, y_pred_proba)
    tracker.log_model(model, model_type="keras")
```

4. Model lifecycle management:
```python
# Get best model version
best_version = tracker.get_best_model(
    "customer_behavior_model",
    metric="weighted_avg_f1"
)

if best_version:
    # Promote to production
    tracker.promote_model(
        "customer_behavior_model",
        best_version,
        "Production"
    )
```

#### MLflow Features

1. **Experiment Tracking**
   - Log parameters (model config, hyperparameters)
   - Track metrics (accuracy, F1-score, etc.)
   - Store artifacts (plots, model files)
   - Compare different runs

2. **Model Management**
   - Version control for models
   - Model stage transitions
   - Performance monitoring
   - Model lineage tracking

3. **Visualization**
   - Confusion matrices
   - ROC curves
   - Training history plots
   - Metric comparisons

4. **Integration with Pipeline**
   - Automatic tracking in training pipeline
   - Online update monitoring
   - Performance evaluation logging
   - Model version management

#### Best Practices

1. **Experiment Organization**
   - Use meaningful run names
   - Tag important runs
   - Document experiment purpose
   - Track data versions

2. **Model Management**
   - Regular performance evaluation
   - Clear stage transitions
   - Version documentation
   - Performance thresholds

3. **Monitoring**
   - Track key metrics
   - Monitor model drift
   - Log data statistics
   - Document model changes

4. **Artifact Management**
   - Store model files
   - Save evaluation plots
   - Track data samples
   - Document configurations

## Testing

Run unit tests:
```bash
python -m pytest tests/
```

## Configuration

Key configuration files:
- `src/config.py`: Model and training parameters
- `pipeline/scheduler.py`: Pipeline scheduling settings
- `mlops/mlflow_tracking.py`: MLflow tracking configuration

## Dependencies

See `requirements.txt` for a complete list of dependencies. Key packages include:
- TensorFlow/Keras for model training
- scikit-learn for metrics and preprocessing
- MLflow for experiment tracking
- APScheduler for pipeline orchestration
- SQLite for data storage

> Daily check update on 2025-12-11T12:50:07Z
