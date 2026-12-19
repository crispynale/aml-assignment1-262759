import csv
import os
from datetime import datetime


LOG_FIELDS = [
    "date",
    "experiment",
    "model",
    "split_type",
    "hyperparameters",
    "val_accuracy",
    "test_accuracy",
    "time_sec",
    "notes",
]


def log_experiment(
    log_path: str,
    experiment: str,
    model: str,
    split_type: str,
    hyperparameters: str,
    val_accuracy: float,
    time_sec: float,
    test_accuracy: str = "",
    notes: str = "",
):
    """Appends one training run to experiment_log.csv."""
    exists = os.path.exists(log_path)
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(
            {
                "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "experiment": experiment,
                "model": model,
                "split_type": split_type,
                "hyperparameters": hyperparameters,
                "val_accuracy": f"{val_accuracy:.4f}",
                "test_accuracy": f"{test_accuracy:.4f}" if isinstance(test_accuracy, (int, float)) else test_accuracy,
                "time_sec": f"{time_sec:.2f}",
                "notes": notes,
            }
        )
