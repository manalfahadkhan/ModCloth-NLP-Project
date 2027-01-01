import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, LSTM, Dropout
from tensorflow.keras.callbacks import EarlyStopping


# -----------------------------
# 1. SETTINGS
# -----------------------------

random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

DATA_PATH = "data/processed/manal_cleaned.csv"
RESULTS_DIR = "results"

TEXT_COLUMN = "clean_text"
TARGETS = ["fit", "quality"]

MAX_WORDS = 15000
MAX_LENGTH = 100
EPOCHS = 8
BATCH_SIZE = 64

os.makedirs(RESULTS_DIR, exist_ok=True)


# -----------------------------
# 2. LOAD DATA
# -----------------------------

df = pd.read_csv(DATA_PATH)

df[TEXT_COLUMN] = df[TEXT_COLUMN].fillna("").astype(str)
df = df[df[TEXT_COLUMN].str.strip() != ""]

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# -----------------------------
# 3. EVALUATION FUNCTION
# -----------------------------

def evaluate_lstm(target, y_test, predictions, classes):

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, average="weighted", zero_division=0
    )

    recall = recall_score(
        y_test, predictions, average="weighted", zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, average="weighted", zero_division=0
    )

    print("\nLSTM -", target)
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=np.arange(len(classes)),
            target_names=[str(c) for c in classes],
            zero_division=0
        )
    )

    report = pd.DataFrame([{
        "Model": "LSTM",
        "Target": target,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }])

    report.to_csv(
        f"{RESULTS_DIR}/LSTM_{target}_metrics.csv",
        index=False
    )

    # Confusion matrix
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=np.arange(len(classes)),
        display_labels=[str(c) for c in classes],
        xticks_rotation=45
    )

    plt.title(f"LSTM - {target} Confusion Matrix")
    plt.tight_layout()
    plt.savefig(
        f"{RESULTS_DIR}/LSTM_{target}_confusion_matrix.png"
    )
    plt.close()


# -----------------------------
# 4. TRAIN LSTM MODEL
# -----------------------------

def train_lstm(X_train, X_test, y_train, y_test, target, classes):

    print(f"\nTraining LSTM for {target}...")

    tokenizer = Tokenizer(
        num_words=MAX_WORDS,
        oov_token="<OOV>"
    )

    tokenizer.fit_on_texts(X_train)

    train_sequences = tokenizer.texts_to_sequences(X_train)
    test_sequences = tokenizer.texts_to_sequences(X_test)

    X_train_pad = pad_sequences(
        train_sequences,
        maxlen=MAX_LENGTH,
        padding="post",
        truncating="post"
    )

    X_test_pad = pad_sequences(
        test_sequences,
        maxlen=MAX_LENGTH,
        padding="post",
        truncating="post"
    )

    number_of_classes = len(classes)

    model = Sequential([
        tf.keras.Input(shape=(MAX_LENGTH,)),
        Embedding(MAX_WORDS, 64, mask_zero=True),
        LSTM(64),
        Dropout(0.3),
        Dense(32, activation="relu"),
        Dense(number_of_classes, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True
    )

    history = model.fit(
        X_train_pad,
        y_train,
        validation_split=0.2,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stop],
        verbose=1
    )

    probabilities = model.predict(X_test_pad, verbose=0)
    predictions = np.argmax(probabilities, axis=1)

    model.save(f"{RESULTS_DIR}/LSTM_{target}.keras")

    with open(
        f"{RESULTS_DIR}/LSTM_{target}_tokenizer.json",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(tokenizer.to_json())

    evaluate_lstm(
        target, y_test, predictions, classes
    )

    # Accuracy graph
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title(f"LSTM - {target} Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/LSTM_{target}_accuracy.png")
    plt.close()


# -----------------------------
# 5. TRAIN LSTM FOR BOTH TARGETS
# -----------------------------

for target in TARGETS:

    print("\n================================")
    print("TARGET:", target)
    print("================================")

    target_df = df.dropna(subset=[target]).copy()

    X = target_df[TEXT_COLUMN].values

    encoder = LabelEncoder()
    y = encoder.fit_transform(target_df[target].astype(str))

    # Same split settings as Member 1
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    train_lstm(
        X_train, X_test, y_train, y_test, target, encoder.classes_
    )


# -----------------------------
# 6. COMPARE ANN, RNN AND LSTM
# -----------------------------

print("\n================================")
print("COMPARING ALL THREE MODELS")
print("================================")

all_results = []

for target in TARGETS:

    for model_name in ["ANN", "RNN", "LSTM"]:

        file_path = (
            f"{RESULTS_DIR}/{model_name}_{target}_metrics.csv"
        )

        if os.path.exists(file_path):

            result = pd.read_csv(file_path)
            all_results.append(result)

        else:
            print("Missing result file:", file_path)


if all_results:

    comparison = pd.concat(all_results, ignore_index=True)

    comparison.to_csv(
        f"{RESULTS_DIR}/final_model_comparison.csv",
        index=False
    )

    print("\nFINAL MODEL COMPARISON:")
    print(comparison.to_string(index=False))

    # Compare accuracy for each target
    for target in TARGETS:

        target_results = comparison[
            comparison["Target"] == target
        ]

        if not target_results.empty:

            plt.figure()

            plt.bar(
                target_results["Model"],
                target_results["Accuracy"]
            )

            plt.title(f"Model Accuracy Comparison - {target}")
            plt.xlabel("Model")
            plt.ylabel("Accuracy")
            plt.ylim(0, 1)
            plt.tight_layout()

            plt.savefig(
                f"{RESULTS_DIR}/comparison_{target}_accuracy.png"
            )

            plt.close()

    print("\nComparison saved successfully!")

else:

    print(
        "\nNo comparison results found. "
        "Run Member 1's ANN and RNN code first."
    )


print("\n================================")
print("MEMBER 2 WORK COMPLETED!")
print("LSTM training and comparison finished.")
print("================================")