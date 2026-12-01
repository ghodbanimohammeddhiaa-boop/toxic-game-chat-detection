"""
Toxic Game Chat Detection and Moderation
Python implementation using the CONDA dataset and Multinomial Naive Bayes.

Run from the project root:
    python src/toxic_chat_detection.py

The script trains on CONDA_train.csv and evaluates on the separately supplied,
labelled CONDA_valid.csv. No hyperparameters were tuned on the validation set,
so its score is an honest held-out result. CONDA_test.csv has no labels, so the
script only checks that it is unlabelled and does not score it.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_fscore_support,
)
from sklearn.naive_bayes import MultinomialNB
from wordcloud import WordCloud


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
TRAIN_FILE = DATA_DIR / "CONDA_train.csv"
VALID_FILE = DATA_DIR / "CONDA_valid.csv"
TEST_FILE = DATA_DIR / "CONDA_test.csv"

RANDOM_STATE = 123
MAX_DF = 0.99
POSITIVE_LABEL = "toxic"
NEGATIVE_LABEL = "not_toxic"
LABEL_ORDER = [NEGATIVE_LABEL, POSITIVE_LABEL]

# The CONDA intent labels are mapped to the binary task used in this project:
# O = non-toxic; A, E and I = toxic.
def create_binary_label(intent_class: str) -> str:
    return NEGATIVE_LABEL if str(intent_class).strip() == "O" else POSITIVE_LABEL


stemmer = PorterStemmer()
stop_words = set(ENGLISH_STOP_WORDS)


def tokenize_and_stem(text: str) -> list[str]:
    """Normalize a chat message and return stemmed word tokens."""
    text = str(text).lower()
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    tokens = text.split()
    return [stemmer.stem(token) for token in tokens if token not in stop_words]


def load_dataset(path: Path, require_labels: bool = True) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Make sure you extracted the project ZIP without changing its folder structure."
        )
    frame = pd.read_csv(path)
    required = {"utterance"}
    if require_labels:
        required.add("intentClass")
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {sorted(missing)}")
    frame["utterance"] = frame["utterance"].fillna("").astype(str)
    if require_labels:
        frame["label"] = frame["intentClass"].apply(create_binary_label)
    return frame


def save_wordcloud(texts: pd.Series, output_path: Path) -> None:
    tokens = []
    for message in texts:
        tokens.extend(tokenize_and_stem(message))
    if not tokens:
        print("Word cloud skipped: no tokens remained after preprocessing.")
        return
    cloud = WordCloud(
        width=1200,
        height=600,
        background_color="white",
        max_words=120,
        collocations=False,
        random_state=RANDOM_STATE,
    ).generate(" ".join(tokens))
    plt.figure(figsize=(12, 6))
    plt.imshow(cloud, interpolation="bilinear")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train = load_dataset(TRAIN_FILE)
    valid = load_dataset(VALID_FILE)

    print("=" * 68)
    print("TOXIC GAME CHAT DETECTION — PYTHON")
    print("=" * 68)
    print(f"Training rows:   {len(train):,}")
    print(f"Validation rows: {len(valid):,}")
    print("\nTraining label distribution:")
    print(train["label"].value_counts().to_string())
    print("\nValidation label distribution:")
    print(valid["label"].value_counts().to_string())

    # The official CONDA test file ships without labels, so it cannot be scored.
    if TEST_FILE.exists():
        test = load_dataset(TEST_FILE, require_labels=False)
        print(f"\nTest file found: {len(test):,} rows, "
              f"labelled = {'intentClass' in test.columns}. Not used for scoring.")
    else:
        print("\nTest file not found (optional). It is unlabelled and not needed.")

    # Many chat messages repeat ("gg", "noob"), so some validation messages
    # also appear verbatim in training. Measure how many.
    train_texts = set(train["utterance"].str.lower().str.strip())
    seen_mask = valid["utterance"].str.lower().str.strip().isin(train_texts).to_numpy()
    print(f"Validation messages that also appear in training: {seen_mask.mean():.1%}")

    # Fit vocabulary on training messages only to prevent information leakage.
    vectorizer = CountVectorizer(
        tokenizer=tokenize_and_stem,
        token_pattern=None,
        lowercase=False,
        max_df=MAX_DF,
    )
    X_train = vectorizer.fit_transform(train["utterance"])
    X_valid = vectorizer.transform(valid["utterance"])
    y_train = train["label"]
    y_valid = valid["label"]

    print(f"\nVocabulary size: {len(vectorizer.get_feature_names_out()):,}")
    print(f"Training matrix: {X_train.shape}")
    print(f"Validation matrix: {X_valid.shape}")

    model = MultinomialNB()
    model.fit(X_train, y_train)
    predictions = model.predict(X_valid)

    matrix = confusion_matrix(y_valid, predictions, labels=LABEL_ORDER)
    accuracy = accuracy_score(y_valid, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_valid, predictions, labels=[POSITIVE_LABEL], average="binary", pos_label=POSITIVE_LABEL, zero_division=0
    )

    unseen = ~seen_mask
    u_p, u_r, u_f1, _ = precision_recall_fscore_support(
        y_valid[unseen], predictions[unseen], labels=[POSITIVE_LABEL],
        average="binary", pos_label=POSITIVE_LABEL, zero_division=0,
    )
    print(f"\nOnly messages NOT seen in training ({unseen.sum():,} rows): "
          f"precision {u_p:.4f}, recall {u_r:.4f}, F1 {u_f1:.4f}")

    print("\nCONFUSION MATRIX")
    print("Rows = actual; columns = predicted")
    print(pd.DataFrame(
        matrix,
        index=[f"Actual {label}" for label in LABEL_ORDER],
        columns=[f"Predicted {label}" for label in LABEL_ORDER],
    ).to_string())

    report = classification_report(
        y_valid,
        predictions,
        labels=LABEL_ORDER,
        target_names=LABEL_ORDER,
        zero_division=0,
    )
    print("\nCLASSIFICATION REPORT")
    print(report)
    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Toxic precision:   {precision:.4f}")
    print(f"Toxic recall:      {recall:.4f}")
    print(f"Toxic F1-score:    {f1:.4f}")

    # Save evaluation outputs for the report and GitHub repository.
    report_path = RESULTS_DIR / "classification_report.txt"
    report_path.write_text(
        "Evaluation split: CONDA_valid.csv (separate labelled validation set)\n"
        f"Training rows: {len(train)}\nValidation rows: {len(valid)}\n"
        f"Vocabulary size: {X_train.shape[1]}\nAccuracy: {accuracy:.6f}\n"
        f"Toxic precision: {precision:.6f}\nToxic recall: {recall:.6f}\n"
        f"Toxic F1-score: {f1:.6f}\n\n"
        f"Validation messages also seen in training: {seen_mask.mean():.4f}\n"
        f"Unseen-only subset ({unseen.sum()} rows): precision {u_p:.6f}, recall {u_r:.6f}, F1 {u_f1:.6f}\n\n"
        "Confusion matrix (rows=actual; columns=predicted; order=not_toxic,toxic):\n"
        f"{matrix}\n\nClassification report:\n{report}",
        encoding="utf-8",
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix, display_labels=LABEL_ORDER
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title("Naive Bayes — CONDA validation set")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=180)
    plt.close()

    # Export a compact sample of validation predictions for manual review.
    prediction_output = valid[["utterance", "label"]].copy()
    prediction_output["predicted_label"] = predictions
    prediction_output.to_csv(
        RESULTS_DIR / "validation_predictions.csv", index=False, encoding="utf-8"
    )

    save_wordcloud(train["utterance"], RESULTS_DIR / "wordcloud.png")

    # A transparent illustrative rule-based baseline; not the trained model.
    offensive_words = {
        "die", "kill", "retard", "idiot", "useless", "noob", "stupid"
    }

    def detect_offensive(message: str) -> str:
        words = set(re.findall(r"[a-z]+", str(message).lower()))
        return POSITIVE_LABEL if words.intersection(offensive_words) else NEGATIVE_LABEL

    examples = [
        "you are so stupid",
        "nice play team",
        "kill yourself idiot",
        "good job",
        "you useless noob",
    ]
    pd.DataFrame({
        "message": examples,
        "rule_based_classification": [detect_offensive(x) for x in examples],
    }).to_csv(RESULTS_DIR / "rule_based_examples.csv", index=False)

    print("\nSaved outputs in:", RESULTS_DIR)
    print("- classification_report.txt")
    print("- confusion_matrix.png")
    print("- validation_predictions.csv")
    print("- wordcloud.png")
    print("- rule_based_examples.csv")
    print("\nNote: the rule-based detector is a separate illustrative component.")
    print("It does not determine the Naive Bayes model's predictions.")


if __name__ == "__main__":
    main()
