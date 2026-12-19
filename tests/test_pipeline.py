"""Tests for data preparation, tuning, training and the exported model."""

import json
from pathlib import Path

import numpy as np
import pytest

from flowers import data, train, tune
from flowers.predict import FlowerClassifier


@pytest.fixture(scope="session")
def counts(cfg):
    """Prepared dataset, used by the tests below."""
    return data.prepare(cfg)


def stems(cfg, split):
    """Names of the original photos in a split, per class."""
    files = (Path(cfg.data.processed_dir) / split).glob("*/*.jpg")
    return {(f.parent.name, f.stem.split("_aug")[0]) for f in files}


def test_only_training_images_are_augmented(cfg, counts):
    assert counts == {"train": 18 * 3, "validation": 9, "test": 9}
    for split in ("validation", "test"):
        assert not list((Path(cfg.data.processed_dir) / split).glob("*/*_aug*"))


def test_no_photo_is_in_two_splits(cfg, counts):
    train_set, validation, test = (stems(cfg, s) for s in ("train", "validation", "test"))
    assert not train_set & validation and not train_set & test and not validation & test


def test_exact_copies_are_skipped(tmp_path):
    for name in ("a", "b"):
        (tmp_path / "daisy").mkdir(exist_ok=True)
        (tmp_path / "daisy" / f"{name}.jpg").write_bytes(b"same")
    (tmp_path / "daisy" / "notes.txt").write_text("no image")
    paths, labels = data.list_unique_images(tmp_path)
    assert len(paths) == 1 and labels == ["daisy"]


@pytest.fixture(scope="session")
def metrics(cfg, counts):
    """Full pipeline on the tiny dataset."""
    params = tune.tune(cfg)
    assert params["units"] in cfg.tuning.units
    return train.train(cfg)


def test_training_writes_all_results(cfg, metrics):
    assert 0 <= metrics["test_accuracy"] <= 1
    assert json.loads(Path(cfg.evaluation.metrics_path).read_text()) == metrics
    for path in (*cfg.evaluation.values(), cfg.model.keras_path, cfg.model.tflite_path):
        assert Path(path).stat().st_size > 0


def test_exported_model_returns_probabilities(cfg, metrics):
    classifier = FlowerClassifier(cfg.model.tflite_path, cfg.model.labels_path)
    result = classifier.predict_array(np.zeros((1, 32, 32, 3)))
    assert classifier.labels == ["daisy", "roses", "tulips"]
    assert result.sum() == pytest.approx(1, abs=1e-3)
