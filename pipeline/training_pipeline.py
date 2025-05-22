import os
import logging
from datetime import datetime
from typing import Tuple, Dict
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import load_data
from src.feature_engineering import extract_features_and_label
from src.model import create_model, save_model
from src.config import MODEL_CONFIG, TRAINING_CONFIG, MODEL_DIR

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def prepare_data(
    db_path: str = "data/raw/customer_behavior.db"
) -> Tuple[np.ndarray, np.ndarray]:
    """Load and prepare data for training."""
    logger.info("Loading data from database...")
    data_generator = load_data(db_path)
    
    features_list = []
    labels_list = []
    current_date = datetime.now()
    
    for user_info, transactions in data_generator:
        features, label = extract_features_and_label(
            user_info, transactions, current_date
        )
        features_list.append(features)
        labels_list.append(label)
    
    X = np.array(features_list)
    y = np.array(labels_list)
    
    logger.info("Data loaded successfully. Shape: {}".format(X.shape))
    return X, y


def evaluate_model(
    model: tf.keras.Model, X_test: np.ndarray, y_test: np.ndarray
) -> Dict:
    """Evaluate the model and generate performance metrics."""
    logger.info("Evaluating model...")
    
    # Get predictions
    y_pred = model.predict(X_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    # Generate classification report
    class_names = ["Churned", "Idle", "Active"]
    report = classification_report(
        y_test, y_pred_classes, target_names=class_names, output_dict=True
    )
    
    # Generate confusion matrix
    cm = confusion_matrix(y_test, y_pred_classes)
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # Save the plot
    os.makedirs(MODEL_DIR, exist_ok=True)
    plt.savefig(os.path.join(MODEL_DIR, 'confusion_matrix.png'))
    plt.close()
    
    return report

def main():
    """Main training pipeline."""
    try:
        # Prepare data
        X, y = prepare_data()
        
        # Split data into train, validation, and test sets
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y,
            test_size=TRAINING_CONFIG['test_split'],
            random_state=TRAINING_CONFIG['random_state']
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val,
            test_size=TRAINING_CONFIG['validation_split'],
            random_state=TRAINING_CONFIG['random_state']
        )
        
        logger.info("Data split complete. Shapes:")
        logger.info("Train: {}".format(X_train.shape))
        logger.info("Validation: {}".format(X_val.shape))
        logger.info("Test: {}".format(X_test.shape))
        
        # Create and train model
        logger.info("Creating and training model...")
        model = create_model(input_dim=X.shape[1])
        
        # Add TensorBoard callback
        log_dir = os.path.join(
            MODEL_DIR, 'logs', datetime.now().strftime("%Y%m%d-%H%M%S")
        )
        tensorboard_callback = tf.keras.callbacks.TensorBoard(
            log_dir=log_dir,
            histogram_freq=1
        )
        
        # Add early stopping callback
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=MODEL_CONFIG['early_stopping_patience'],
            restore_best_weights=True
        )
        
        # Train the model
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=MODEL_CONFIG['epochs'],
            batch_size=MODEL_CONFIG['batch_size'],
            callbacks=[tensorboard_callback, early_stopping]
        )
        
        # Evaluate model
        evaluation_report = evaluate_model(model, X_test, y_test)
        logger.info("Model evaluation complete.")
        logger.info("\nClassification Report:")
        logger.info(classification_report(
            y_test,
            np.argmax(model.predict(X_test), axis=1),
            target_names=["Churned", "Idle", "Active"]
        ))
        
        # Log evaluation metrics
        logger.info("\nDetailed Evaluation Metrics:")
        for class_name in ["Churned", "Idle", "Active"]:
            metrics = evaluation_report[class_name]
            logger.info("\n{}:".format(class_name))
            logger.info("Precision: {:.3f}".format(metrics['precision']))
            logger.info("Recall: {:.3f}".format(metrics['recall']))
            logger.info("F1-score: {:.3f}".format(metrics['f1-score']))
        
        # Save model
        model_path = os.path.join(MODEL_DIR, 'model.keras')
        save_model(model, model_path)
        logger.info("Model saved to {}".format(model_path))
        
        # Plot training history
        plt.figure(figsize=(12, 4))
        
        # Plot accuracy
        plt.subplot(1, 2, 1)
        plt.plot(history.history['accuracy'], label='Training Accuracy')
        plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        
        # Plot loss
        plt.subplot(1, 2, 2)
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        # Save the plot
        plt.savefig(os.path.join(MODEL_DIR, 'training_history.png'))
        plt.close()
        
        logger.info("Training pipeline completed successfully.")
        
    except Exception as e:
        logger.error("Error in training pipeline: {}".format(str(e)))
        raise


if __name__ == "__main__":
    main() 