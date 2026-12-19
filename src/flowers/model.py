"""Model building blocks: MobileNetV2 backbone and a small classification head."""

from pathlib import Path

import numpy as np
import tensorflow as tf
from omegaconf import DictConfig
from tensorflow.keras import layers

from flowers.data import load_split


def build_backbone(image_size: int, weights: str | None) -> tf.keras.Model:
    """Frozen MobileNetV2 that turns an image into 1280 features."""
    backbone = tf.keras.applications.MobileNetV2(
        include_top=False, input_shape=(image_size, image_size, 3), pooling="avg", weights=weights
    )
    backbone.trainable = False
    return backbone


def build_head(n_features: int, n_classes: int, params: dict) -> tf.keras.Model:
    """Dense layer with dropout, followed by a softmax."""
    inputs = layers.Input((n_features,))
    x = layers.Dropout(params["dropout"])(inputs)
    x = layers.Dense(params["units"], activation="relu")(x)
    x = layers.Dropout(params["dropout"])(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)
    head = tf.keras.Model(inputs, outputs, name="head")
    compile_model(head, params["learning_rate"], params["weight_decay"])
    return head


def compile_model(model: tf.keras.Model, learning_rate: float, weight_decay: float) -> None:
    """Compile for integer class labels."""
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate, weight_decay=weight_decay),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def assemble(backbone: tf.keras.Model, head: tf.keras.Model, image_size: int) -> tf.keras.Model:
    """Combine scaling, backbone and head, so the model accepts raw 0-255 pixels."""
    inputs = layers.Input((image_size, image_size, 3))
    x = layers.Rescaling(1 / 127.5, offset=-1)(inputs)  # MobileNetV2 expects -1 to 1
    x = backbone(x, training=False)  # keeps batch normalisation fixed
    return tf.keras.Model(inputs, head(x), name="flower_classifier")


def extract_features(cfg: DictConfig) -> dict:
    """Run the frozen backbone once, so that tuning only has to train the small head."""
    path = Path(cfg.model.features_path)
    backbone = build_backbone(cfg.data.image_size, cfg.model.backbone_weights)
    arrays = {}
    for split in ("train", "validation"):
        dataset = load_split(cfg, split, batch_size=64)
        features, labels = [], []
        for images, batch_labels in dataset:
            features.append(backbone(images / 127.5 - 1, training=False).numpy())
            labels.append(batch_labels.numpy())
        arrays[f"x_{split}"] = np.concatenate(features)
        arrays[f"y_{split}"] = np.concatenate(labels)
        arrays["class_names"] = np.array(dataset.class_names)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return arrays


def early_stopping(patience: int) -> tf.keras.callbacks.EarlyStopping:
    """Stop when the validation loss no longer improves and restore the best weights."""
    return tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=patience, restore_best_weights=True
    )
