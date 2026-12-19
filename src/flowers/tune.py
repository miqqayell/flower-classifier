"""Hyperparameter tuning with Optuna; every trial is a nested MLflow run."""

import json
from pathlib import Path

import hydra
import mlflow
import optuna
import tensorflow as tf
from omegaconf import DictConfig

from flowers.model import build_head, early_stopping, extract_features


def suggest_params(trial: optuna.Trial, space: DictConfig) -> dict:
    """Pick one combination from the search space in the config."""
    return {
        "units": trial.suggest_categorical("units", list(space.units)),
        "dropout": trial.suggest_float("dropout", *space.dropout),
        "learning_rate": trial.suggest_float("learning_rate", *space.learning_rate, log=True),
        "weight_decay": trial.suggest_float("weight_decay", *space.weight_decay, log=True),
        "batch_size": trial.suggest_categorical("batch_size", list(space.batch_size)),
    }


class ReportToOptuna(tf.keras.callbacks.Callback):
    """Report the validation loss after each epoch, so weak trials stop early."""

    def __init__(self, trial: optuna.Trial):
        super().__init__()
        self.trial = trial

    def on_epoch_end(self, epoch, logs=None):
        """Send the loss to Optuna and stop when it is worse than the median."""
        self.trial.report(logs["val_loss"], epoch)
        if self.trial.should_prune():
            self.trial.set_user_attr("pruned", True)
            self.model.stop_training = True


def tune(cfg: DictConfig) -> dict:
    """Search for the best head and save its parameters."""
    data = extract_features(cfg)
    validation = (data["x_validation"], data["y_validation"])

    def objective(trial: optuna.Trial) -> float:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(cfg.seed)
        params = suggest_params(trial, cfg.tuning)
        with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
            mlflow.log_params(params)
            head = build_head(data["x_train"].shape[1], len(data["class_names"]), params)
            history = head.fit(
                data["x_train"],
                data["y_train"],
                validation_data=validation,
                epochs=cfg.tuning.epochs,
                batch_size=params["batch_size"],
                callbacks=[early_stopping(cfg.tuning.patience), ReportToOptuna(trial)],
                verbose=0,
            ).history
            best = min(range(len(history["val_loss"])), key=history["val_loss"].__getitem__)
            mlflow.log_metric("val_loss", history["val_loss"][best])
            mlflow.log_metric("val_accuracy", history["val_accuracy"][best])
            trial.set_user_attr("val_accuracy", history["val_accuracy"][best])
            pruned = trial.user_attrs.get("pruned", False)
            mlflow.set_tag("pruned", pruned)
        if pruned:  # raised after the MLflow run has closed, so it is not shown as failed
            raise optuna.TrialPruned()
        return history["val_loss"][best]

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment)
    with mlflow.start_run(run_name="tuning"):
        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=cfg.seed),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3),
        )
        study.optimize(objective, n_trials=cfg.tuning.trials)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_val_loss", study.best_value)
        mlflow.log_metric("best_val_accuracy", study.best_trial.user_attrs["val_accuracy"])

    path = Path(cfg.tuning.best_params_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(study.best_params, indent=2) + "\n")
    return study.best_params


@hydra.main(version_base="1.3", config_path="../../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    """Command-line entry point."""
    print("Best parameters:", tune(cfg))


if __name__ == "__main__":
    main()
