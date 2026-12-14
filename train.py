import argparse
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight

matplotlib.use("Agg")
import matplotlib.pyplot as plt


EPOCHS = 15
BATCH_SIZE = 32
INITIAL_LEARNING_RATE = 0.01
LEARNING_RATE_SCHEDULE = "constant"

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "phishing_model.joblib"
REPORT_PATH = BASE_DIR / "evaluation_report.txt"
CONFUSION_MATRIX_PATH = BASE_DIR / "confusion_matrix.png"
EPOCH_REPORT_PATH = BASE_DIR / "epoch_report.csv"
TRAINING_CURVES_PATH = BASE_DIR / "training_curves.png"
EXPECTED_COLUMNS = ["id", "text", "language", "label", "source", "is_simulated"]
LABEL_MAP = {
    "likely legitimate": 0,
    "phishing": 1,
    "spam": 1,
}


def find_dataset() -> Path:
    candidates: list[Path] = []
    for path in sorted(BASE_DIR.glob("*.csv")):
        try:
            columns = pd.read_csv(
                path,
                encoding="utf-8-sig",
                nrows=0,
            ).columns.tolist()
        except (OSError, UnicodeError, pd.errors.ParserError):
            continue
        if columns == EXPECTED_COLUMNS:
            candidates.append(path)

    if len(candidates) != 1:
        names = ", ".join(path.name for path in candidates) or "none"
        raise RuntimeError(
            f"Expected exactly one CSV with columns {EXPECTED_COLUMNS}, "
            f"found: {names}"
        )
    return candidates[0]


def load_dataset(path: Path) -> tuple[pd.Series, pd.Series]:
    data = pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype=str,
        na_filter=False,
    )

    if data.columns.tolist() != EXPECTED_COLUMNS:
        raise ValueError(
            f"Unexpected CSV columns. Expected {EXPECTED_COLUMNS}, "
            f"found {data.columns.tolist()}"
        )

    data["text"] = data["text"].str.strip()
    normalized_labels = data["label"].str.strip().str.lower()
    usable = data["text"].ne("") & normalized_labels.ne("")
    dropped_rows = int((~usable).sum())
    if dropped_rows:
        print(f"Dropped {dropped_rows} row(s) with a missing message or label.")

    data = data.loc[usable].copy()
    normalized_labels = normalized_labels.loc[usable]
    unknown_labels = sorted(set(normalized_labels) - set(LABEL_MAP))
    if unknown_labels:
        raise ValueError(f"Unknown label value(s): {unknown_labels}")

    target = normalized_labels.map(LABEL_MAP).astype(int)
    return data["text"], target


def train_epochs(
    train_vectors,
    test_vectors,
    train_labels: pd.Series,
    test_labels: pd.Series,
    batch_size: int,
    learning_rate: float,
) -> tuple[SGDClassifier, pd.DataFrame]:
    classifier = SGDClassifier(
        loss="log_loss",
        learning_rate=LEARNING_RATE_SCHEDULE,
        eta0=learning_rate,
        random_state=42,
    )
    # partial_fit does not accept "balanced"; equivalent fixed weights do.
    classes = np.array([0, 1])
    classifier.class_weight = dict(
        zip(
            classes,
            compute_class_weight(
                class_weight="balanced",
                classes=classes,
                y=train_labels,
            ),
        )
    )
    records: list[dict[str, float | int]] = []
    num_batches = (len(train_labels) + batch_size - 1) // batch_size

    for epoch in range(1, EPOCHS + 1):
        rng = np.random.default_rng(42 + epoch)
        shuffled_indices = rng.permutation(len(train_labels))
        for batch_start in range(0, len(shuffled_indices), batch_size):
            batch_indices = shuffled_indices[
                batch_start : batch_start + batch_size
            ]
            classifier.partial_fit(
                train_vectors[batch_indices],
                train_labels.iloc[batch_indices],
                classes=[0, 1],
            )

        train_probabilities = classifier.predict_proba(train_vectors)
        test_probabilities = classifier.predict_proba(test_vectors)
        train_predictions = classifier.predict(train_vectors)
        test_predictions = classifier.predict(test_vectors)
        record = {
            "epoch": epoch,
            "batch_size": batch_size,
            "num_batches": num_batches,
            "learning_rate": float(classifier.eta0),
            "train_loss": log_loss(train_labels, train_probabilities, labels=[0, 1]),
            "val_loss": log_loss(
                test_labels, test_probabilities, labels=[0, 1]
            ),
            "train_accuracy": accuracy_score(train_labels, train_predictions),
            "val_accuracy": accuracy_score(test_labels, test_predictions),
        }
        records.append(record)
        print(
            f"Epoch {epoch:02d}/{EPOCHS} - "
            f"batch size: {record['batch_size']}, "
            f"batches: {record['num_batches']}, "
            f"lr: {record['learning_rate']:.6f}, "
            f"train loss: {record['train_loss']:.4f}, "
            f"val loss: {record['val_loss']:.4f}, "
            f"train acc: {record['train_accuracy']:.4f}, "
            f"val acc: {record['val_accuracy']:.4f}"
        )

    return classifier, pd.DataFrame.from_records(records)


def save_training_curves(epoch_metrics: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(17, 4.5))

    axes[0].plot(
        epoch_metrics["epoch"],
        epoch_metrics["train_loss"],
        marker="o",
        label="Training",
    )
    axes[0].plot(
        epoch_metrics["epoch"],
        epoch_metrics["val_loss"],
        marker="o",
        label="Validation",
    )
    axes[0].set(title="Log-Loss by Epoch", xlabel="Epoch", ylabel="Log-Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(
        epoch_metrics["epoch"],
        epoch_metrics["train_accuracy"],
        marker="o",
        label="Training",
    )
    axes[1].plot(
        epoch_metrics["epoch"],
        epoch_metrics["val_accuracy"],
        marker="o",
        label="Validation",
    )
    axes[1].set(title="Accuracy by Epoch", xlabel="Epoch", ylabel="Accuracy")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    batch_size = int(epoch_metrics["batch_size"].iloc[0])
    axes[2].plot(
        epoch_metrics["epoch"],
        epoch_metrics["learning_rate"],
        marker="o",
        color="green",
        label="Effective LR",
    )
    axes[2].set(
        title=f"Learning Rate by Epoch (batch_size={batch_size})",
        xlabel="Epoch",
        ylabel="Learning Rate",
    )
    axes[2].ticklabel_format(axis="y", style="plain", useOffset=False)
    axes[2].grid(alpha=0.25)
    axes[2].legend()

    figure.tight_layout()
    figure.savefig(TRAINING_CURVES_PATH, dpi=150)
    plt.close(figure)


def evaluate(
    model: Pipeline,
    texts: pd.Series,
    labels: pd.Series,
    epoch_metrics: pd.DataFrame,
) -> None:
    predictions = model.predict(texts)
    metrics = {
        "Accuracy": accuracy_score(labels, predictions),
        "Precision": precision_score(labels, predictions, zero_division=0),
        "Recall": recall_score(labels, predictions, zero_division=0),
        "F1-score": f1_score(labels, predictions, zero_division=0),
    }
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])

    print("\nEvaluation results")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    print("Confusion matrix:")
    print(matrix)

    class_report = classification_report(
        labels,
        predictions,
        target_names=["Legitimate", "Phishing"],
        digits=4,
        zero_division=0,
    )
    report_lines = [
        "Phishing Detection Model Evaluation",
        "===================================",
        "",
        "Hyperparameters Summary",
        "-----------------------",
        f"Batch Size: {int(epoch_metrics['batch_size'].iloc[0])}",
        f"Total Batches per Epoch: {int(epoch_metrics['num_batches'].iloc[0])}",
        f"Learning Rate Schedule: {LEARNING_RATE_SCHEDULE}",
        f"Initial LR: {epoch_metrics['learning_rate'].iloc[0]:.8f}",
        f"Final LR: {epoch_metrics['learning_rate'].iloc[-1]:.8f}",
        f"Epochs: {EPOCHS}",
        "",
        "Epoch Metrics",
        "-------------",
        epoch_metrics.to_string(index=False),
        "",
        "Classification Report",
        "---------------------",
        class_report.rstrip(),
        "",
        "Final Metrics",
        "-------------",
        *(f"{name}: {value:.4f}" for name, value in metrics.items()),
        "",
        "Confusion matrix (rows=true, columns=predicted):",
        "                 Legitimate  Phishing",
        f"Legitimate       {matrix[0, 0]:>10}  {matrix[0, 1]:>8}",
        f"Phishing         {matrix[1, 0]:>10}  {matrix[1, 1]:>8}",
        "",
        "Class mapping: 0 = Legitimate, 1 = Phishing/Spam",
    ]
    REPORT_PATH.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Legitimate", "Phishing"],
    )
    display.plot(cmap="Blues", colorbar=True, values_format="d")
    display.ax_.set_title("Phishing Detection Confusion Matrix")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=150)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the phishing detector.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"mini-batch size (default: {BATCH_SIZE})",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=INITIAL_LEARNING_RATE,
        help=(
            f"constant learning rate (default: {INITIAL_LEARNING_RATE}); "
            f"schedule: {LEARNING_RATE_SCHEDULE}"
        ),
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.lr <= 0:
        parser.error("--lr must be greater than 0")
    return args


def main() -> None:
    args = parse_args()
    dataset_path = find_dataset()
    texts, labels = load_dataset(dataset_path)
    if labels.nunique() != 2:
        raise ValueError("Training data must contain both legitimate and phishing labels.")

    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts,
        labels,
        test_size=0.2,
        stratify=labels,
        random_state=42,
    )

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=5000,
    )
    train_vectors = vectorizer.fit_transform(train_texts)
    test_vectors = vectorizer.transform(test_texts)
    classifier, epoch_metrics = train_epochs(
        train_vectors,
        test_vectors,
        train_labels,
        test_labels,
        args.batch_size,
        args.lr,
    )
    model = Pipeline(
        steps=[
            ("tfidf", vectorizer),
            ("clf", classifier),
        ]
    )

    joblib.dump(model, MODEL_PATH, compress=3)
    epoch_metrics.to_csv(EPOCH_REPORT_PATH, index=False)
    save_training_curves(epoch_metrics)
    print(f"Loaded {len(texts)} messages from {dataset_path.name}.")
    print(f"Saved model to {MODEL_PATH.name}.")
    print(f"Saved epoch metrics to {EPOCH_REPORT_PATH.name}.")
    print(f"Saved training curves to {TRAINING_CURVES_PATH.name}.")

    evaluate(model, test_texts, test_labels, epoch_metrics)
    print(f"Saved report to {REPORT_PATH.name}.")
    print(f"Saved confusion matrix to {CONFUSION_MATRIX_PATH.name}.")


if __name__ == "__main__":
    main()
