import os
import re
import time
import json
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from gensim.models import FastText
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
from tensorflow.keras.layers import Input, Dense, Dropout, Embedding, SimpleRNN
from tensorflow.keras.callbacks import EarlyStopping


# ---------------- SETTINGS ----------------

random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

DATA_PATH = "data/processed/manal_cleaned.csv"
FASTTEXT_PATH = "models/embeddings/fasttext.model"
RESULTS_DIR = "results/assignment3"

TEXT_COLUMN = "clean_text"
TARGETS = ["fit", "quality"]

MAX_WORDS = 15000
MAX_LENGTH = 100
EPOCHS = 8
BATCH_SIZE = 64

os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------- LOAD DATA ----------------

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)
df[TEXT_COLUMN] = df[TEXT_COLUMN].fillna("").astype(str)
df = df[df[TEXT_COLUMN].str.strip() != ""]

print("Loading pretrained FastText model...")

fasttext_model = FastText.load(FASTTEXT_PATH)
wv = fasttext_model.wv
EMBEDDING_DIM = wv.vector_size

print("FastText loaded. Embedding size:", EMBEDDING_DIM)


# ---------------- TEXT VECTORS FOR ANN ----------------

def get_mean_vectors(texts):
    vectors = []

    for text in texts:
        words = re.findall(r"\b\w+\b", str(text).lower())
        word_vectors = []

        for word in words:
            try:
                word_vectors.append(wv[word])
            except KeyError:
                continue

        if word_vectors:
            vectors.append(np.mean(word_vectors, axis=0))
        else:
            vectors.append(np.zeros(EMBEDDING_DIM))

    return np.array(vectors, dtype=np.float32)


# ---------------- METRICS AND RESULTS ----------------

def evaluate_model(model, X_test, y_test, class_names,
                   target, model_name, prediction_function):

    y_prob = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)

    metrics = {
        "Model": model_name,
        "Target": target,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Macro Precision": precision_score(
            y_test, y_pred, average="macro", zero_division=0
        ),
        "Macro Recall": recall_score(
            y_test, y_pred, average="macro", zero_division=0
        ),
        "Macro F1": f1_score(
            y_test, y_pred, average="macro", zero_division=0
        ),
        "Weighted Precision": precision_score(
            y_test, y_pred, average="weighted", zero_division=0
        ),
        "Weighted Recall": recall_score(
            y_test, y_pred, average="weighted", zero_division=0
        ),
        "Weighted F1": f1_score(
            y_test, y_pred, average="weighted", zero_division=0
        ),
        "Parameters": model.count_params()
    }

    print(f"\n{model_name} - {target} results")
    print(classification_report(
        y_test, y_pred, target_names=class_names, zero_division=0
    ))

    report = classification_report(
        y_test, y_pred, target_names=class_names, zero_division=0
    )

    report_path = os.path.join(
        RESULTS_DIR, f"{model_name}_{target}_classification_report.txt"
    )
    with open(report_path, "w", encoding="utf-8") as file:
        file.write(report)

    pd.DataFrame([metrics]).to_csv(
        os.path.join(RESULTS_DIR, f"{model_name}_{target}_metrics.csv"),
        index=False
    )

    # Confusion matrix
    display = ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=class_names, xticks_rotation=45
    )
    plt.title(f"{model_name} - {target} Confusion Matrix")
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            RESULTS_DIR, f"{model_name}_{target}_confusion_matrix.png"
        )
    )
    plt.close()

    return y_pred, metrics


# ---------------- ANN MODEL ----------------

def train_ann(X_train, X_val, X_test, y_train, y_val, y_test,
              class_names, target, test_texts):

    print(f"\nTraining ANN for {target}...")

    model = Sequential([
        Input(shape=(EMBEDDING_DIM,)),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(len(class_names), activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True
    )

    start = time.time()

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stop],
        verbose=1
    )

    training_time = time.time() - start

    model.save(os.path.join(RESULTS_DIR, f"ANN_{target}.keras"))

    y_pred, metrics = evaluate_model(
        model, X_test, y_test, class_names,
        target, "ANN", None
    )

    metrics["Training Time (seconds)"] = training_time

    pd.DataFrame([metrics]).to_csv(
        os.path.join(RESULTS_DIR, f"ANN_{target}_metrics.csv"),
        index=False
    )

    # Training accuracy plot
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title(f"ANN - {target} Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f"ANN_{target}_accuracy.png"))
    plt.close()

    # Save five incorrect predictions
    errors = []
    for i in range(len(y_test)):
        if y_pred[i] != y_test[i]:
            errors.append({
                "Text": test_texts[i],
                "Actual": class_names[y_test[i]],
                "Predicted": class_names[y_pred[i]]
            })

    pd.DataFrame(errors[:5]).to_csv(
        os.path.join(RESULTS_DIR, f"ANN_{target}_incorrect_examples.csv"),
        index=False
    )

    # Five raw-text prediction examples
    examples = test_texts[:5]
    example_vectors = get_mean_vectors(examples)
    example_predictions = np.argmax(
        model.predict(example_vectors, verbose=0), axis=1
    )

    pd.DataFrame({
        "Text": examples,
        "Predicted": [class_names[i] for i in example_predictions]
    }).to_csv(
        os.path.join(RESULTS_DIR, f"ANN_{target}_five_predictions.csv"),
        index=False
    )

    print("ANN completed for", target)


# ---------------- RNN MODEL ----------------

def train_rnn(train_texts, val_texts, test_texts,
              y_train, y_val, y_test, class_names, target):

    print(f"\nTraining RNN for {target}...")

    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(train_texts)

    X_train = pad_sequences(
        tokenizer.texts_to_sequences(train_texts),
        maxlen=MAX_LENGTH, padding="post", truncating="post"
    )
    X_val = pad_sequences(
        tokenizer.texts_to_sequences(val_texts),
        maxlen=MAX_LENGTH, padding="post", truncating="post"
    )
    X_test = pad_sequences(
        tokenizer.texts_to_sequences(test_texts),
        maxlen=MAX_LENGTH, padding="post", truncating="post"
    )

    embedding_matrix = np.zeros((MAX_WORDS, EMBEDDING_DIM))

    for word, index in tokenizer.word_index.items():
        if index < MAX_WORDS:
            try:
                embedding_matrix[index] = wv[word]
            except KeyError:
                pass

    model = Sequential([
        Input(shape=(MAX_LENGTH,)),
        Embedding(
            input_dim=MAX_WORDS,
            output_dim=EMBEDDING_DIM,
            weights=[embedding_matrix],
            mask_zero=True,
            trainable=True
        ),
        SimpleRNN(64),
        Dropout(0.3),
        Dense(32, activation="relu"),
        Dense(len(class_names), activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True
    )

    start = time.time()

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stop],
        verbose=1
    )

    training_time = time.time() - start

    model.save(os.path.join(RESULTS_DIR, f"RNN_{target}.keras"))

    tokenizer_json = tokenizer.to_json()
    with open(
        os.path.join(RESULTS_DIR, f"RNN_{target}_tokenizer.json"),
        "w", encoding="utf-8"
    ) as file:
        file.write(tokenizer_json)

    y_pred, metrics = evaluate_model(
        model, X_test, y_test, class_names,
        target, "RNN", None
    )

    metrics["Training Time (seconds)"] = training_time

    pd.DataFrame([metrics]).to_csv(
        os.path.join(RESULTS_DIR, f"RNN_{target}_metrics.csv"),
        index=False
    )

    # Training accuracy plot
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title(f"RNN - {target} Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f"RNN_{target}_accuracy.png"))
    plt.close()

    # Save five incorrect predictions
    errors = []
    for i in range(len(y_test)):
        if y_pred[i] != y_test[i]:
            errors.append({
                "Text": test_texts[i],
                "Actual": class_names[y_test[i]],
                "Predicted": class_names[y_pred[i]]
            })

    pd.DataFrame(errors[:5]).to_csv(
        os.path.join(RESULTS_DIR, f"RNN_{target}_incorrect_examples.csv"),
        index=False
    )

    # Five raw-text prediction examples
    examples = test_texts[:5]
    example_sequences = pad_sequences(
        tokenizer.texts_to_sequences(examples),
        maxlen=MAX_LENGTH, padding="post", truncating="post"
    )
    example_predictions = np.argmax(
        model.predict(example_sequences, verbose=0), axis=1
    )

    pd.DataFrame({
        "Text": examples,
        "Predicted": [class_names[i] for i in example_predictions]
    }).to_csv(
        os.path.join(RESULTS_DIR, f"RNN_{target}_five_predictions.csv"),
        index=False
    )

    print("RNN completed for", target)


# ---------------- RUN BOTH MODELS ----------------

for target in TARGETS:

    print("\n================================")
    print("TARGET:", target)
    print("================================")

    target_df = df.dropna(subset=[target]).copy()

    texts = target_df[TEXT_COLUMN].tolist()

    encoder = LabelEncoder()
    labels = encoder.fit_transform(target_df[target].astype(str))
    class_names = encoder.classes_.tolist()

    # Same 70/15/15 split for ANN and RNN
    all_indices = np.arange(len(texts))

    train_indices, temp_indices = train_test_split(
        all_indices,
        test_size=0.30,
        random_state=42,
        stratify=labels
    )

    val_indices, test_indices = train_test_split(
        temp_indices,
        test_size=0.50,
        random_state=42,
        stratify=labels[temp_indices]
    )

    # Save split information for the LSTM team member
    split_data = target_df.iloc[
        np.concatenate([train_indices, val_indices, test_indices])
    ].copy()

    split_data["split"] = (
        ["train"] * len(train_indices)
        + ["validation"] * len(val_indices)
        + ["test"] * len(test_indices)
    )

    split_data.to_csv(
        os.path.join(RESULTS_DIR, f"{target}_shared_split.csv"),
        index=True
    )

    train_texts = [texts[i] for i in train_indices]
    val_texts = [texts[i] for i in val_indices]
    test_texts = [texts[i] for i in test_indices]

    y_train = labels[train_indices]
    y_val = labels[val_indices]
    y_test = labels[test_indices]

    # ANN uses mean-pooled FastText vectors
    X_train_ann = get_mean_vectors(train_texts)
    X_val_ann = get_mean_vectors(val_texts)
    X_test_ann = get_mean_vectors(test_texts)

    train_ann(
        X_train_ann, X_val_ann, X_test_ann,
        y_train, y_val, y_test,
        class_names, target, test_texts
    )

    # RNN uses ordered FastText word-vector sequences
    train_rnn(
        train_texts, val_texts, test_texts,
        y_train, y_val, y_test,
        class_names, target
    )


print("\n================================")
print("MEMBER 1 WORK COMPLETED!")
print("ANN and RNN results saved in results/assignment3.")
print("================================")