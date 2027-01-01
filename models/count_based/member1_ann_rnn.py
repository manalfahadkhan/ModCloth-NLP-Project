import os
import json
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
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
from tensorflow.keras.layers import Dense, Embedding, SimpleRNN, Dropout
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
# 2. LOAD AND CLEAN DATA
# -----------------------------

df = pd.read_csv(DATA_PATH)

df[TEXT_COLUMN] = df[TEXT_COLUMN].fillna("").astype(str)
df = df[df[TEXT_COLUMN].str.strip() != ""]

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# -----------------------------
# 3. FUNCTION TO EVALUATE MODEL
# -----------------------------

def evaluate_model(model_name, target, y_test, predictions, classes):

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

    print("\n", model_name, "-", target)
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
        "Model": model_name,
        "Target": target,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }])

    report.to_csv(
        f"{RESULTS_DIR}/{model_name}_{target}_metrics.csv",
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

    plt.title(f"{model_name} - {target} Confusion Matrix")
    plt.tight_layout()
    plt.savefig(
        f"{RESULTS_DIR}/{model_name}_{target}_confusion_matrix.png"
    )
    plt.close()


# -----------------------------
# 4. TRAIN ANN MODEL
# -----------------------------

def train_ann(X_train, X_test, y_train, y_test, target, classes):

    print(f"\nTraining ANN for {target}...")

    vectorizer = TfidfVectorizer(
        max_features=5000,
        stop_words="english"
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Convert sparse TF-IDF data into smaller dense vectors
    components = min(
        200,
        X_train_tfidf.shape[0] - 1,
        X_train_tfidf.shape[1] - 1
    )

    if components < 1:
        raise ValueError("Not enough data/features to train ANN.")

    svd = TruncatedSVD(
        n_components=components,
        random_state=42
    )

    X_train_ann = svd.fit_transform(X_train_tfidf)
    X_test_ann = svd.transform(X_test_tfidf)

    number_of_classes = len(classes)

    model = Sequential([
        tf.keras.Input(shape=(components,)),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(64, activation="relu"),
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
        X_train_ann,
        y_train,
        validation_split=0.2,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stop],
        verbose=1
    )

    probabilities = model.predict(X_test_ann, verbose=0)
    predictions = np.argmax(probabilities, axis=1)

    model.save(f"{RESULTS_DIR}/ANN_{target}.keras")

    import joblib
    joblib.dump(
        vectorizer,
        f"{RESULTS_DIR}/ANN_{target}_vectorizer.pkl"
    )
    joblib.dump(
        svd,
        f"{RESULTS_DIR}/ANN_{target}_svd.pkl"
    )

    evaluate_model(
        "ANN", target, y_test, predictions, classes
    )

    # Accuracy graph
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title(f"ANN - {target} Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/ANN_{target}_accuracy.png")
    plt.close()


# -----------------------------
# 5. TRAIN SIMPLE RNN MODEL
# -----------------------------

def train_rnn(X_train, X_test, y_train, y_test, target, classes):

    print(f"\nTraining Simple RNN for {target}...")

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
        SimpleRNN(64),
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

    model.save(f"{RESULTS_DIR}/RNN_{target}.keras")

    with open(
        f"{RESULTS_DIR}/RNN_{target}_tokenizer.json",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(tokenizer.to_json())

    evaluate_model(
        "RNN", target, y_test, predictions, classes
    )

    # Accuracy graph
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title(f"RNN - {target} Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/RNN_{target}_accuracy.png")
    plt.close()


# -----------------------------
# 6. RUN BOTH MODELS
# -----------------------------

for target in TARGETS:

    print("\n================================")
    print("TARGET:", target)
    print("================================")

    target_df = df.dropna(subset=[target]).copy()

    X = target_df[TEXT_COLUMN].values

    encoder = LabelEncoder()
    y = encoder.fit_transform(target_df[target].astype(str))

    # Save class names for future predictions
    np.save(
        f"{RESULTS_DIR}/{target}_classes.npy",
        encoder.classes_
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    train_ann(
        X_train, X_test, y_train, y_test, target, encoder.classes_
    )

    train_rnn(
        X_train, X_test, y_train, y_test, target, encoder.classes_
    )


print("\n================================")
print("MEMBER 1 WORK COMPLETED!")
print("ANN and RNN results are saved in the results folder.")
print("================================")