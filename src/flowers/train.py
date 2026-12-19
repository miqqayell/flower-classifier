"""Train the final model, fine-tune it, test it once and export it for the web app."""

import json
from pathlib import Path

import hydra
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)

from flowers.data import load_split  # noqa: E402
from flowers.model import (  # noqa: E402
    assemble,
    build_backbone,
    build_head,
    compile_model,
    early_stopping,
)


def train_head(cfg: DictConfig, data, params: dict):
    """Train the classification head on the stored backbone features."""
    head = build_head(data["x_train"].shape[1], len(data["class_names"]), params)
    history = head.fit(
        data["x_train"],
        data["y_train"],
        validation_data=(data["x_validation"], data["y_validation"]),
        epochs=cfg.training.epochs,
        batch_size=params["batch_size"],
        callbacks=[early_stopping(cfg.training.patience)],
        verbose=2,
    )
    return head, history.history


def fine_tune(cfg: DictConfig, model, backbone, params: dict) -> dict:
    """Unfreeze the last backbone layers and continue with a very small learning rate."""
    backbone.trainable = True
    for layer in backbone.layers[: -cfg.training.fine_tune_layers]:
        layer.trainable = False
    compile_model(model, cfg.training.fine_tune_learning_rate, params["weight_decay"])
    batch = cfg.training.fine_tune_batch_size
    validation = load_split(cfg, "validation", batch)
    before = model.evaluate(validation, verbose=0)
    old_weights = model.get_weights()
    history = model.fit(
        load_split(cfg, "train", batch, shuffle=True).prefetch(tf.data.AUTOTUNE),
        validation_data=validation,
        epochs=cfg.training.fine_tune_epochs,
        callbacks=[early_stopping(2)],
        verbose=2,
    ).history
    if min(history["val_loss"]) > before[0]:  # keep the old model if this did not help
        model.set_weights(old_weights)
    return history


def evaluate(
    cfg: DictConfig, model, split: str = "test"
) -> tuple[dict, str, np.ndarray, np.ndarray]:
    """Return metrics, a report per class, and the true and predicted labels."""
    dataset = load_split(cfg, split, batch_size=64)
    truth = np.concatenate([labels.numpy() for _, labels in dataset])
    predicted = model.predict(dataset, verbose=0).argmax(axis=1)
    metrics = {
        f"{split}_accuracy": float(accuracy_score(truth, predicted)),
        f"{split}_macro_f1": float(f1_score(truth, predicted, average="macro")),
    }
    report = classification_report(truth, predicted, target_names=dataset.class_names, digits=3)
    return metrics, report, truth, predicted


def save_plots(cfg: DictConfig, histories: list[dict], truth, predicted, names) -> None:
    """Save the learning curves and the confusion matrix."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, metric in zip(axes, ("loss", "accuracy"), strict=True):
        train = sum((h[metric] for h in histories), [])
        validation = sum((h[f"val_{metric}"] for h in histories), [])
        axis.plot(range(1, len(train) + 1), train, label="train")
        axis.plot(range(1, len(validation) + 1), validation, label="validation")
        axis.axvline(
            len(histories[0][metric]) + 0.5, color="grey", ls="--", label="fine-tuning starts"
        )
        axis.set(xlabel="epoch", ylabel=metric)
        axis.legend()
    figure.tight_layout()
    figure.savefig(cfg.evaluation.curves_path, dpi=130)
    display = ConfusionMatrixDisplay.from_predictions(
        truth, predicted, display_labels=names, cmap="Greens", xticks_rotation=30, colorbar=False
    )
    display.figure_.tight_layout()
    display.figure_.savefig(cfg.evaluation.confusion_matrix_path, dpi=130)
    plt.close("all")


def export_tflite(model, names: list[str], tflite_path: Path, labels_path: Path) -> None:
    """Convert to TensorFlow Lite, which keeps the web container small."""
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_path.parent.mkdir(parents=True, exist_ok=True)
    tflite_path.write_bytes(converter.convert())
    labels_path.write_text(json.dumps(list(names)) + "\n")


def evaluate_tflite(cfg: DictConfig) -> float:
    """Test accuracy of the exported model, to check that converting did no harm."""
    from flowers.predict import FlowerClassifier

    classifier = FlowerClassifier(cfg.model.tflite_path, cfg.model.labels_path)
    correct = total = 0
    for images, labels in load_split(cfg, "test", batch_size=1):
        probabilities = classifier.predict_array(images.numpy())
        correct += int(probabilities.argmax() == int(labels[0]))
        total += 1
    return correct / total


def train(cfg: DictConfig) -> dict:
    """Run the full training and log everything to MLflow."""
    tf.keras.utils.set_random_seed(cfg.seed)
    params = json.loads(Path(cfg.tuning.best_params_path).read_text())
    data = np.load(cfg.model.features_path)
    names = [str(name) for name in data["class_names"]]
    for path in (cfg.model.keras_path, cfg.evaluation.metrics_path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment)
    with mlflow.start_run(run_name="final_model"):
        mlflow.log_params(params)
        mlflow.log_params(OmegaConf.to_container(cfg.training))
        mlflow.log_params({f"aug_{k}": v for k, v in cfg.augmentation.items()})

        head, head_history = train_head(cfg, data, params)
        backbone = build_backbone(cfg.data.image_size, cfg.model.backbone_weights)
        model = assemble(backbone, head, cfg.data.image_size)
        compile_model(model, params["learning_rate"], params["weight_decay"])
        metrics = {
            f"head_only_{key}": value
            for key, value in evaluate(cfg, model, "validation")[0].items()
        }
        histories = [head_history, fine_tune(cfg, model, backbone, params)]
        metrics |= evaluate(cfg, model, "validation")[0]
        test_metrics, report, truth, predicted = evaluate(cfg, model)
        metrics |= test_metrics

        model.save(cfg.model.keras_path)
        export_tflite(model, names, Path(cfg.model.tflite_path), Path(cfg.model.labels_path))
        metrics["tflite_test_accuracy"] = evaluate_tflite(cfg)

        step = 0
        for history in histories:
            for values in zip(*history.values(), strict=True):
                mlflow.log_metrics(dict(zip(history, map(float, values), strict=True)), step=step)
                step += 1
        mlflow.log_metrics(metrics)
        Path(cfg.evaluation.metrics_path).write_text(json.dumps(metrics, indent=2) + "\n")
        Path(cfg.evaluation.report_path).write_text(report)
        save_plots(cfg, histories, truth, predicted, names)
        for path in cfg.evaluation.values():
            mlflow.log_artifact(path, "evaluation")
        for path in (cfg.model.keras_path, cfg.model.tflite_path, cfg.model.labels_path):
            mlflow.log_artifact(path, "model")
    print(report)
    return metrics


@hydra.main(version_base="1.3", config_path="../../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    """Command-line entry point."""
    print(json.dumps(train(cfg), indent=2))


if __name__ == "__main__":
    main()
