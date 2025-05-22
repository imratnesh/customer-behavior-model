import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
from typing import List, Tuple


def create_model(input_dim: int) -> tf.keras.Model:
    """Create and compile the neural network model."""
    inputs = layers.Input(shape=(input_dim,))
    x = layers.Dense(128, activation='relu')(inputs)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(32, activation='relu')(x)
    outputs = layers.Dense(3, activation='softmax')(x)  # 3 classes: churned, idle, active

    model = models.Model(inputs=inputs, outputs=outputs)
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


def train_model(
    X: List[List[float]],
    y: List[int],
    validation_split: float = 0.2,
    epochs: int = 100,
    batch_size: int = 32
) -> Tuple[tf.keras.Model, tf.keras.callbacks.History]:
    """Train the model on the provided data."""
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)

    model = create_model(input_dim=X.shape[1])

    # Add early stopping
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True
    )

    history = model.fit(
        X, y,
        validation_split=validation_split,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stopping]
    )

    return model, history


def save_model(model: tf.keras.Model, path: str) -> None:
    """Save the model to disk."""
    model.save(path)


def load_model(path: str) -> tf.keras.Model:
    """Load a saved model from disk."""
    return tf.keras.models.load_model(path)
