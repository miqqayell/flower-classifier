"""Shared fixtures: a tiny dataset and a config that trains in seconds."""

import numpy as np
import pytest
from hydra import compose, initialize
from PIL import Image

COLOURS = {"daisy": (235, 235, 235), "roses": (200, 20, 40), "tulips": (230, 120, 200)}


@pytest.fixture(scope="session")
def cfg(tmp_path_factory):
    """Config with all paths in a temporary folder and a backbone without downloads."""
    root = tmp_path_factory.mktemp("project")
    rng = np.random.default_rng(0)
    for name, colour in COLOURS.items():
        folder = root / "raw" / name
        folder.mkdir(parents=True)
        for number in range(12):
            noise = rng.integers(-20, 20, (60, 50, 3))
            pixels = np.clip(np.array(colour) + noise, 0, 255).astype("uint8")
            Image.fromarray(pixels).save(folder / f"{number}.jpg")
    with initialize(version_base="1.3", config_path="../conf"):
        config = compose("config")
    config.data.raw_dir = str(root / "raw")
    config.data.processed_dir = str(root / "processed")
    config.data.update(image_size=32, load_margin=4, validation_share=0.25, test_share=0.25)
    config.augmentation.copies_per_image = 2
    config.model.backbone_weights = None
    for group, keys in {
        "model": ["features_path", "keras_path", "tflite_path", "labels_path"],
        "tuning": ["best_params_path"],
        "evaluation": ["metrics_path", "report_path", "confusion_matrix_path", "curves_path"],
    }.items():
        for key in keys:
            config[group][key] = str(root / config[group][key])
    config.tuning.update(trials=2, epochs=2)
    config.training.update(epochs=2, fine_tune_epochs=1, fine_tune_layers=2)
    config.mlflow.tracking_uri = f"sqlite:///{root / 'mlflow.db'}"
    return config
