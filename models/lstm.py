import re
import json
import random
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from gensim.models import FastText
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint


PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_DIR / "data" / "processed" / "manal_cleaned.csv"
FASTTEXT_MODEL_PATH = PROJECT_DIR / "models" / "embeddings" / "fasttext.model"
RESULTS_DIR = PROJECT_DIR / "results" / "assignment3" / "lstm"

TARGET_COLUMNS = ["fit", "quality"]

MAX_VOCAB_SIZE = 15000
MAX_SEQUENCE_LENGTH = 100

LSTM_UNITS = 64
DROPOUT_RATE = 0.30
BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 0.001
RANDOM_SEED = 42

PAD_ID = 0
UNK_ID = 1


def set_seeds():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)


def tokenize_text(text):
    return re.findall(r"\b\w+\b", str(text).lower())


def build_vocabulary(texts):
    word_counts = {}

    for text in texts:
        for word in tokenize_text(text):
            word_counts[word] = word_counts.get(word, 0) + 1

    sorted_words = sorted(
        word_counts.items(),
        key=lambda item: item[1],
        reverse=True
    )

    vocabulary = {
        "<PAD>": PAD_ID,
        "<UNK>": UNK_ID
    }

    for word, count in sorted_words:
        if len(vocabulary) >= MAX_VOCAB_SIZE:
            break

        if word not in vocabulary:
            vocabulary[word] = len(vocabulary)

    return vocabulary


def create_sequences(texts, vocabulary):
    sequences = []

    for text in texts:
        tokens = tokenize_text(text)

        sequence = [
            vocabulary.get(token, UNK_ID)
            for token in tokens
        ]

        sequence = sequence[:MAX_SEQUENCE_LENGTH]

        padding_length = MAX_SEQUENCE_LENGTH - len(sequence)

        sequence = sequence + [PAD_ID] * padding_length

        sequences.append(sequence)

    return np.array(sequences, dtype=np.int32)


def create_embedding_matrix(vocabulary, fasttext_model):
    embedding_dimension = fasttext_model.wv.vector_size

    embedding_matrix = np.zeros(
        (len(vocabulary), embedding_dimension),
        dtype=np.float32
    )

    for word, index in vocabulary.items():
        if word in ["<PAD>", "<UNK>"]:
            continue

        embedding_matrix[index] = fasttext_model.wv[word]

    return embedding_matrix


def build_lstm_model(embedding_matrix, number_of_classes):

    inputs = Input(
        shape=(MAX_SEQUENCE_LENGTH,),
        name="input_sequence"
    )

    embedding_layer = Embedding(
        input_dim=embedding_matrix.shape[0],
        output_dim=embedding_matrix.shape[1],
        weights=[embedding_matrix],
        mask_zero=True,
        trainable=False,
        name="fasttext_embedding"
    )

    embedded = embedding_layer(inputs)

    lstm_output = LSTM(
        LSTM_UNITS,
        name="lstm"
    )(embedded)

    x = Dropout(
        DROPOUT_RATE,
        name="dropout"
    )(lstm_output)

    x = Dense(
        32,
        activation="relu",
        name="dense_hidden"
    )(x)

    outputs = Dense(
        number_of_classes,
        activation="softmax",
        name="output"
    )(x)

    model = Model(
        inputs=inputs,
        outputs=outputs
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def save_training_graphs(history, target, output_dir):

    plt.figure(figsize=(8, 5))

    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

    plt.title(f"LSTM Accuracy - {target}")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / f"{target}_accuracy.png",
        dpi=300
    )

    plt.close()

    plt.figure(figsize=(8, 5))

    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")

    plt.title(f"LSTM Loss - {target}")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / f"{target}_loss.png",
        dpi=300
    )

    plt.close()


def save_confusion_matrix(y_true, y_pred, class_names, target, output_dir):

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(len(class_names))
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title(f"LSTM Confusion Matrix - {target}")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()

    plt.savefig(
        output_dir / f"{target}_confusion_matrix.png",
        dpi=300
    )

    plt.close()


def save_model_summary(model, summary_path):

    with open(summary_path, "w", encoding="utf-8") as file:
        model.summary(
            print_fn=lambda line: file.write(line + "\n")
        )


def train_and_evaluate(
    data,
    target,
    fasttext_model
):

    print("\n" + "=" * 60)
    print(f"TRAINING LSTM FOR: {target.upper()}")
    print("=" * 60)

    output_dir = RESULTS_DIR / target
    output_dir.mkdir(parents=True, exist_ok=True)

    target_data = data[
        ["clean_text", target]
    ].copy()

    target_data = target_data.dropna(
        subset=["clean_text", target]
    )

    target_data["clean_text"] = target_data["clean_text"].astype(str)

    target_data = target_data[
        target_data["clean_text"].str.strip() != ""
    ]

    target_data = target_data.drop_duplicates(
        subset=["clean_text"]
    ).reset_index(drop=True)

    texts = target_data["clean_text"].tolist()
    labels = target_data[target].values

    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)

    class_names = [
        str(label)
        for label in label_encoder.classes_
    ]

    number_of_classes = len(class_names)

    print(f"Target: {target}")
    print(f"Total samples: {len(texts)}")
    print(f"Number of classes: {number_of_classes}")
    print(f"Classes: {class_names}")

    all_indices = np.arange(len(texts))

    train_indices, temporary_indices = train_test_split(
        all_indices,
        test_size=0.30,
        random_state=RANDOM_SEED,
        stratify=encoded_labels
    )

    validation_indices, test_indices = train_test_split(
        temporary_indices,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=encoded_labels[temporary_indices]
    )

    train_texts = [
        texts[index]
        for index in train_indices
    ]

    vocabulary = build_vocabulary(train_texts)

    embedding_matrix = create_embedding_matrix(
        vocabulary,
        fasttext_model
    )

    sequences = create_sequences(
        texts,
        vocabulary
    )

    X_train = sequences[train_indices]
    X_validation = sequences[validation_indices]
    X_test = sequences[test_indices]

    y_train = encoded_labels[train_indices]
    y_validation = encoded_labels[validation_indices]
    y_test = encoded_labels[test_indices]

    np.save(output_dir / "X_train.npy", X_train)
    np.save(output_dir / "X_validation.npy", X_validation)
    np.save(output_dir / "X_test.npy", X_test)

    np.save(output_dir / "y_train.npy", y_train)
    np.save(output_dir / "y_validation.npy", y_validation)
    np.save(output_dir / "y_test.npy", y_test)

    np.save(output_dir / "embedding_matrix.npy", embedding_matrix)

    np.savez_compressed(
        output_dir / "padded_sequences.npz",
        sequences=sequences,
        labels=encoded_labels,
        train_indices=train_indices,
        validation_indices=validation_indices,
        test_indices=test_indices
    )

    with open(
        output_dir / "vocabulary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            vocabulary,
            file,
            ensure_ascii=False,
            indent=4
        )

    with open(
        output_dir / "label_mapping.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            {
                str(label): int(index)
                for index, label in enumerate(label_encoder.classes_)
            },
            file,
            ensure_ascii=False,
            indent=4
        )

    model = build_lstm_model(
        embedding_matrix,
        number_of_classes
    )

    save_model_summary(
        model,
        output_dir / "model_summary.txt"
    )

    model_checkpoint = ModelCheckpoint(
        filepath=str(output_dir / "best_model.keras"),
        monitor="val_loss",
        save_best_only=True,
        mode="min",
        verbose=1
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True,
        verbose=1
    )

    print("\nStarting model training...")

    start_time = time.time() if "time" in globals() else None

    history = model.fit(
        X_train,
        y_train,
        validation_data=(
            X_validation,
            y_validation
        ),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[
            model_checkpoint,
            early_stopping
        ],
        verbose=1
    )

    if start_time is not None:
        training_time = time.time() - start_time
    else:
        training_time = None

    best_model = tf.keras.models.load_model(
        output_dir / "best_model.keras"
    )

    test_probabilities = best_model.predict(
        X_test,
        batch_size=BATCH_SIZE,
        verbose=1
    )

    predictions = np.argmax(
        test_probabilities,
        axis=1
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision_macro = precision_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    recall_macro = recall_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    f1_macro = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    precision_weighted = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall_weighted = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1_weighted = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    report = classification_report(
        y_test,
        predictions,
        labels=np.arange(number_of_classes),
        target_names=class_names,
        zero_division=0
    )

    metrics = {
        "target": target,
        "samples": len(texts),
        "training_samples": len(train_indices),
        "validation_samples": len(validation_indices),
        "testing_samples": len(test_indices),
        "number_of_classes": number_of_classes,
        "vocabulary_size": len(vocabulary),
        "embedding_dimension": int(embedding_matrix.shape[1]),
        "sequence_length": MAX_SEQUENCE_LENGTH,
        "lstm_units": LSTM_UNITS,
        "dropout": DROPOUT_RATE,
        "batch_size": BATCH_SIZE,
        "epochs_completed": len(history.history["loss"]),
        "learning_rate": LEARNING_RATE,
        "accuracy": float(accuracy),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "f1_weighted": float(f1_weighted),
        "training_time_seconds": (
            float(training_time)
            if training_time is not None
            else None
        )
    }

    with open(
        output_dir / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metrics,
            file,
            indent=4,
            ensure_ascii=False
        )

    with open(
        output_dir / "classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(report)

    history_data = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }

    with open(
        output_dir / "training_history.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            history_data,
            file,
            indent=4
        )

    save_training_graphs(
        history,
        target,
        output_dir
    )

    save_confusion_matrix(
        y_test,
        predictions,
        class_names,
        target,
        output_dir
    )

    print("\nClassification Report:")
    print(report)

    print("\nFinal Test Results:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro Precision: {precision_macro:.4f}")
    print(f"Macro Recall: {recall_macro:.4f}")
    print(f"Macro F1 Score: {f1_macro:.4f}")
    print(f"Weighted Precision: {precision_weighted:.4f}")
    print(f"Weighted Recall: {recall_weighted:.4f}")
    print(f"Weighted F1 Score: {f1_weighted:.4f}")

    print(f"\nResults saved in: {output_dir}")

    return metrics


def main():

    set_seeds()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Loading dataset...")

    data = pd.read_csv(
        DATA_PATH,
        low_memory=False
    )

    print("Dataset loaded successfully!")
    print(f"Dataset shape: {data.shape}")

    if "clean_text" not in data.columns:
        raise ValueError(
            "The clean_text column was not found in the dataset."
        )

    for target in TARGET_COLUMNS:
        if target not in data.columns:
            raise ValueError(
                f"The target column '{target}' was not found."
            )

    print("\nLoading Assignment 2 FastText model...")

    fasttext_model = FastText.load(
        str(FASTTEXT_MODEL_PATH)
    )

    print("FastText loaded successfully!")
    print(
        f"Embedding dimension: {fasttext_model.wv.vector_size}"
    )

    all_results = []

    for target in TARGET_COLUMNS:

        result = train_and_evaluate(
            data,
            target,
            fasttext_model
        )

        all_results.append(result)

    results_dataframe = pd.DataFrame(all_results)

    results_dataframe.to_csv(
        RESULTS_DIR / "lstm_comparison.csv",
        index=False
    )

    with open(
        RESULTS_DIR / "lstm_comparison.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            all_results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 60)
    print("LSTM TRAINING COMPLETED")
    print("=" * 60)

    print(results_dataframe.to_string(index=False))

    print(f"\nAll results saved in: {RESULTS_DIR}")


if __name__ == "__main__":
    main()