import os
import logging
from datetime import datetime
from typing import Dict, Any, Optional
import mlflow
import mlflow.keras
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import MODEL_DIR, MODEL_CONFIG, TRAINING_CONFIG


# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MLflowTracker:
    def __init__(
        self,
        experiment_name: str = "customer_behavior",
        tracking_uri: str = "sqlite:///mlops/mlflow.db",
        registry_uri: str = "sqlite:///mlops/model_registry.db"
    ):
        """Initialize MLflow tracker.
        
        Args:
            experiment_name: Name of the MLflow experiment
            tracking_uri: URI for MLflow tracking server
            registry_uri: URI for MLflow model registry
        """
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri
        self.registry_uri = registry_uri
        
        # Set up MLflow
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_registry_uri(registry_uri)
        
        # Get or create experiment
        self.experiment = mlflow.get_experiment_by_name(experiment_name)
        if self.experiment is None:
            self.experiment_id = mlflow.create_experiment(experiment_name)
        else:
            self.experiment_id = self.experiment.experiment_id
        
        # Initialize client
        self.client = MlflowClient()
    
    def start_run(
        self,
        run_name: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None
    ) -> mlflow.ActiveRun:
        """Start a new MLflow run.
        
        Args:
            run_name: Name for the run
            tags: Dictionary of tags to add to the run
        
        Returns:
            Active MLflow run
        """
        if run_name is None:
            run_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        return mlflow.start_run(
            experiment_id=self.experiment_id,
            run_name=run_name,
            tags=tags
        )
    
    def log_training_params(self) -> None:
        """Log training parameters to MLflow."""
        # Log model configuration
        mlflow.log_params(MODEL_CONFIG)
        
        # Log training configuration
        mlflow.log_params(TRAINING_CONFIG)
        
        # Log system info
        mlflow.log_params({
            "python_version": os.sys.version,
            "tensorflow_version": mlflow.keras.get_tensorflow_version()
        })
    
    def log_metrics(
        self,
        metrics: Dict[str, float],
        step: Optional[int] = None
    ) -> None:
        """Log metrics to MLflow.
        
        Args:
            metrics: Dictionary of metric names and values
            step: Step number for the metrics
        """
        for name, value in metrics.items():
            mlflow.log_metric(name, value, step=step)
    
    def log_model(
        self,
        model: Any,
        model_name: str = "customer_behavior_model",
        model_type: str = "keras"
    ) -> None:
        """Log model to MLflow.
        
        Args:
            model: Trained model to log
            model_name: Name for the model
            model_type: Type of model ('keras' or 'sklearn')
        """
        if model_type == "keras":
            mlflow.keras.log_model(
                model,
                model_name,
                registered_model_name=model_name
            )
        elif model_type == "sklearn":
            mlflow.sklearn.log_model(
                model,
                model_name,
                registered_model_name=model_name
            )
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
    
    def log_evaluation_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray] = None
    ) -> None:
        """Log evaluation metrics and plots.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities (optional)
        """
        # Generate classification report
        report = classification_report(
            y_true, y_pred,
            target_names=["Churned", "Idle", "Active"],
            output_dict=True
        )
        
        # Log per-class metrics
        for class_name in ["Churned", "Idle", "Active"]:
            metrics = report[class_name]
            for metric_name, value in metrics.items():
                if metric_name != "support":
                    mlflow.log_metric(
                        f"{class_name.lower()}_{metric_name}",
                        value
                    )
        
        # Log confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=["Churned", "Idle", "Active"],
            yticklabels=["Churned", "Idle", "Active"]
        )
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        # Save and log confusion matrix plot
        cm_path = os.path.join(MODEL_DIR, 'confusion_matrix.png')
        plt.savefig(cm_path)
        plt.close()
        mlflow.log_artifact(cm_path)
        
        # Log ROC curves if probabilities are provided
        if y_pred_proba is not None:
            from sklearn.preprocessing import label_binarize
            from sklearn.metrics import roc_curve, auc
            
            # Convert labels to one-hot encoding
            classes = np.unique(y_true)
            y_true_bin = label_binarize(y_true, classes=classes)
            
            # Plot ROC curves
            plt.figure(figsize=(10, 8))
            for i, class_name in enumerate(["Churned", "Idle", "Active"]):
                fpr, tpr, _ = roc_curve(
                    y_true_bin[:, i],
                    y_pred_proba[:, i]
                )
                roc_auc = auc(fpr, tpr)
                
                plt.plot(
                    fpr, tpr,
                    label=f'{class_name} (AUC = {roc_auc:.2f})'
                )
            
            plt.plot([0, 1], [0, 1], 'k--')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('ROC Curves')
            plt.legend(loc="lower right")
            
            # Save and log ROC plot
            roc_path = os.path.join(MODEL_DIR, 'roc_curves.png')
            plt.savefig(roc_path)
            plt.close()
            mlflow.log_artifact(roc_path)
    
    def get_best_model(
        self,
        model_name: str,
        metric: str = "weighted_avg_f1",
        greater_is_better: bool = True
    ) -> Optional[str]:
        """Get the best model version based on a metric.
        
        Args:
            model_name: Name of the registered model
            metric: Metric to use for comparison
            greater_is_better: Whether higher metric values are better
        
        Returns:
            Version of the best model
        """
        try:
            # Get all versions of the model
            versions = self.client.search_model_versions(
                f"name='{model_name}'"
            )
            
            if not versions:
                logger.warning(f"No versions found for model {model_name}")
                return None
            
            # Find version with best metric
            best_version = None
            best_metric = float('-inf') if greater_is_better else float('inf')
            
            for version in versions:
                run = self.client.get_run(version.run_id)
                metric_value = run.data.metrics.get(metric)
                
                if metric_value is not None:
                    if greater_is_better:
                        if metric_value > best_metric:
                            best_metric = metric_value
                            best_version = version.version
                    else:
                        if metric_value < best_metric:
                            best_metric = metric_value
                            best_version = version.version
            
            return best_version
            
        except Exception as e:
            logger.error(f"Error getting best model: {str(e)}")
            return None
    
    def promote_model(
        self,
        model_name: str,
        version: str,
        stage: str = "Production"
    ) -> bool:
        """Promote a model version to a specific stage.
        
        Args:
            model_name: Name of the registered model
            version: Version to promote
            stage: Target stage (e.g., 'Staging', 'Production')
        
        Returns:
            True if promotion was successful
        """
        try:
            self.client.transition_model_version_stage(
                name=model_name,
                version=version,
                stage=stage
            )
            logger.info(
                f"Promoted model {model_name} version {version} to {stage}"
            )
            return True
            
        except Exception as e:
            logger.error(f"Error promoting model: {str(e)}")
            return False


def main():
    """Example usage of MLflowTracker."""
    # Initialize tracker
    tracker = MLflowTracker()
    
    # Start a new run
    with tracker.start_run(run_name="example_run") as run:
        # Log parameters
        tracker.log_training_params()
        
        # Example metrics
        tracker.log_metrics({
            "accuracy": 0.85,
            "weighted_avg_f1": 0.83
        })
        
        # Example evaluation metrics
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 0, 1, 1])
        y_pred_proba = np.array([
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.7, 0.2, 0.1],
            [0.2, 0.6, 0.2],
            [0.1, 0.7, 0.2]
        ])
        
        tracker.log_evaluation_metrics(y_true, y_pred, y_pred_proba)
        
        # Get best model
        best_version = tracker.get_best_model("customer_behavior_model")
        if best_version:
            # Promote to production
            tracker.promote_model(
                "customer_behavior_model",
                best_version,
                "Production"
            )


if __name__ == "__main__":
    main()
    # from mlops.mlflow_tracking import MLflowTracker

    # # Initialize tracker
    # tracker = MLflowTracker()

    # # Start a run
    # with tracker.start_run(run_name="training_run") as run:
    #     # Log parameters
    #     tracker.log_training_params()
        
    #     # Train model
    #     model = train_model(X_train, y_train)
        
    #     # Evaluate and log metrics
    #     y_pred = model.predict(X_test)
    #     y_pred_proba = model.predict_proba(X_test)
    #     tracker.log_evaluation_metrics(y_test, y_pred, y_pred_proba)
        
    #     # Log model
    #     tracker.log_model(model, model_type="keras")

    # Get best model version
    # best_version = tracker.get_best_model(
    #     "customer_behavior_model",
    #     metric="weighted_avg_f1"
    # )

    # if best_version:
    #     # Promote to production
    #     tracker.promote_model(
    #         "customer_behavior_model",
    #         best_version,
    #         "Production"
    #     )
