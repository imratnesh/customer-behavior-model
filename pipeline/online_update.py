import os
import logging
import json
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report
import joblib

from src.data_loader import load_data
from src.feature_engineering import extract_features_and_label
from src.model import create_model, save_model, load_model
from src.config import MODEL_CONFIG, TRAINING_CONFIG, MODEL_DIR, FEATURE_CONFIG


# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class OnlineUpdater:
    def __init__(
        self,
        db_path: str = "data/raw/customer_behavior.db",
        model_dir: str = MODEL_DIR,
        update_interval: int = 3600,  # 1 hour in seconds
        min_samples_for_update: int = 100,
        performance_threshold: float = 0.8
    ):
        """Initialize the online updater.
        
        Args:
            db_path: Path to the SQLite database
            model_dir: Directory to store model versions
            update_interval: Time interval between updates in seconds
            min_samples_for_update: Minimum number of new samples required for update
            performance_threshold: Minimum performance threshold for accepting updates
        """
        self.db_path = db_path
        self.model_dir = model_dir
        self.update_interval = update_interval
        self.min_samples_for_update = min_samples_for_update
        self.performance_threshold = performance_threshold
        
        # Initialize model and metadata
        self.current_model = None
        self.model_metadata = {}
        self.last_update_time = None
        self.load_latest_model()
        
        # Initialize feature cache
        self.feature_cache = {}
        self.last_feature_update = {}
    
    def load_latest_model(self) -> None:
        """Load the latest model version and its metadata."""
        try:
            # Find latest model version
            model_versions = [f for f in os.listdir(self.model_dir) 
                            if f.startswith('model_v') and f.endswith('.keras')]
            if not model_versions:
                logger.warning("No existing model found. Creating new model...")
                self.current_model = create_model(input_dim=FEATURE_CONFIG['input_dim'])
                self.model_metadata = {
                    'version': 1,
                    'created_at': datetime.now().isoformat(),
                    'performance': {}
                }
                return
            
            latest_version = max(model_versions, key=lambda x: int(x.split('_v')[1].split('.')[0]))
            model_path = os.path.join(self.model_dir, latest_version)
            metadata_path = model_path.replace('.keras', '_metadata.json')
            
            # Load model and metadata
            self.current_model = load_model(model_path)
            with open(metadata_path, 'r') as f:
                self.model_metadata = json.load(f)
            
            logger.info(f"Loaded model version {self.model_metadata['version']}")
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise
    
    def update_feature_cache(self, user_id: int, transactions: List) -> None:
        """Update the feature cache for a user with new transactions."""
        current_time = datetime.now()
        
        # Check if cache needs update
        if (user_id in self.last_feature_update and 
            (current_time - self.last_feature_update[user_id]).seconds < self.update_interval):
            return
        
        # Update features
        features, _ = extract_features_and_label(None, transactions, current_time)
        self.feature_cache[user_id] = features
        self.last_feature_update[user_id] = current_time
    
    def get_new_samples(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get new samples since last update."""
        logger.info("Fetching new samples...")
        
        # Calculate time window
        if self.last_update_time is None:
            time_window = timedelta(hours=24)  # Default to 24 hours for first run
        else:
            time_window = datetime.now() - self.last_update_time
        
        # Load data
        data_generator = load_data(self.db_path)
        features_list = []
        labels_list = []
        current_date = datetime.now()
        
        for user_info, transactions in data_generator:
            # Filter transactions within time window
            recent_transactions = [
                t for t in transactions 
                if (current_date - t.timestamp).total_seconds() <= time_window.total_seconds()
            ]
            
            if recent_transactions:
                features, label = extract_features_and_label(
                    user_info, recent_transactions, current_date
                )
                features_list.append(features)
                labels_list.append(label)
        
        if not features_list:
            logger.info("No new samples found")
            return np.array([]), np.array([])
        
        X = np.array(features_list)
        y = np.array(labels_list)
        
        logger.info(f"Found {len(X)} new samples")
        return X, y
    
    def evaluate_update(self, model: tf.keras.Model, X: np.ndarray, y: np.ndarray) -> float:
        """Evaluate model performance on new data."""
        y_pred = model.predict(X)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        report = classification_report(
            y, y_pred_classes,
            target_names=["Churned", "Idle", "Active"],
            output_dict=True
        )
        
        # Calculate weighted average F1-score
        f1_scores = [report[class_name]['f1-score'] for class_name in ["Churned", "Idle", "Active"]]
        weights = [report[class_name]['support'] for class_name in ["Churned", "Idle", "Active"]]
        weighted_f1 = np.average(f1_scores, weights=weights)
        
        return weighted_f1
    
    def update_model(self) -> bool:
        """Update the model with new data if conditions are met."""
        try:
            # Check if enough time has passed
            if (self.last_update_time and 
                (datetime.now() - self.last_update_time).seconds < self.update_interval):
                logger.info("Not enough time has passed since last update")
                return False
            
            # Get new samples
            X_new, y_new = self.get_new_samples()
            
            if len(X_new) < self.min_samples_for_update:
                logger.info(f"Not enough new samples. Found: {len(X_new)}, Required: {self.min_samples_for_update}")
                return False
            
            # Create new model instance
            new_model = create_model(input_dim=X_new.shape[1])
            new_model.set_weights(self.current_model.get_weights())
            
            # Train on new data
            history = new_model.fit(
                X_new, y_new,
                epochs=MODEL_CONFIG['epochs'],
                batch_size=MODEL_CONFIG['batch_size'],
                validation_split=0.2
            )
            
            # Evaluate new model
            performance = self.evaluate_update(new_model, X_new, y_new)
            
            if performance < self.performance_threshold:
                logger.warning(f"New model performance ({performance:.3f}) below threshold ({self.performance_threshold})")
                return False
            
            # Update model and metadata
            self.current_model = new_model
            self.model_metadata['version'] += 1
            self.model_metadata['last_update'] = datetime.now().isoformat()
            self.model_metadata['performance'][str(self.model_metadata['version'])] = performance
            
            # Save new model and metadata
            model_path = os.path.join(
                self.model_dir,
                f"model_v{self.model_metadata['version']}.keras"
            )
            metadata_path = model_path.replace('.keras', '_metadata.json')
            
            save_model(self.current_model, model_path)
            with open(metadata_path, 'w') as f:
                json.dump(self.model_metadata, f, indent=4)
            
            self.last_update_time = datetime.now()
            logger.info(f"Model updated successfully. New version: {self.model_metadata['version']}")
            return True
            
        except Exception as e:
            logger.error(f"Error updating model: {str(e)}")
            return False
    
    def rollback_model(self, version: Optional[int] = None) -> bool:
        """Rollback to a previous model version."""
        try:
            if version is None:
                # Rollback to previous version
                version = self.model_metadata['version'] - 1
            
            model_path = os.path.join(self.model_dir, f"model_v{version}.keras")
            metadata_path = model_path.replace('.keras', '_metadata.json')
            
            if not os.path.exists(model_path):
                logger.error(f"Model version {version} not found")
                return False
            
            # Load model and metadata
            self.current_model = load_model(model_path)
            with open(metadata_path, 'r') as f:
                self.model_metadata = json.load(f)
            
            logger.info(f"Successfully rolled back to model version {version}")
            return True
            
        except Exception as e:
            logger.error(f"Error rolling back model: {str(e)}")
            return False
    
    def predict(self, features: np.ndarray) -> Tuple[int, float]:
        """Make prediction for a single sample."""
        try:
            prediction = self.current_model.predict(features.reshape(1, -1))
            predicted_class = np.argmax(prediction[0])
            confidence = float(prediction[0][predicted_class])
            return predicted_class, confidence
            
        except Exception as e:
            logger.error(f"Error making prediction: {str(e)}")
            raise


def main():
    """Main function to run the online updater."""
    try:
        updater = OnlineUpdater()

        while True:
            # Update model
            updater.update_model()
            
            # Sleep until next update interval
            time.sleep(updater.update_interval)
            
    except KeyboardInterrupt:
        logger.info("Online updater stopped by user")
    except Exception as e:
        logger.error(f"Error in online updater: {str(e)}")
        raise


if __name__ == "__main__":
    main() 
    # from src.online_update import OnlineUpdater

    # updater = OnlineUpdater(
    #     update_interval=3600,  # 1 hour
    #     min_samples_for_update=100,
    #     performance_threshold=0.8
    # )