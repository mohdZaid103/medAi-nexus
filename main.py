"""
Chest X-ray four-class classification:
1. DenseNet121 CNN with ImageNet transfer learning
2. DenseNet121 feature extraction + StandardScaler + RBF SVC

The Kaggle official test split is kept out of training. The COVID Radiography
dataset is stratified into train/validation/test partitions. The same combined
test set is used for both models.

Install:
pip install tensorflow==2.16.2 opencv-python-headless scikit-learn pandas numpy matplotlib seaborn joblib
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score, auc, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.applications.densenet import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.layers import (
    Input, GlobalAveragePooling2D, Dense, Dropout,
    RandomRotation, RandomTranslation, RandomZoom, RandomContrast,
)
from tensorflow.keras.models import Model


CLASSES = ["COVID", "Lung_Opacity", "Normal", "Pneumonia"]
CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASSES)}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}
SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and compare DenseNet121 CNN and DenseNet121 + SVC."
    )
    parser.add_argument("--covid-root", type=Path, required=True)
    parser.add_argument("--kaggle-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("Radiology_AI_Results"))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--covid-test-size", type=float, default=0.15)
    parser.add_argument("--covid-val-size", type=float, default=0.15)
    parser.add_argument("--augmentations-per-image", type=int, default=1)
    parser.add_argument("--svc-c", type=float, default=1.0)
    parser.add_argument("--fine-tune", action="store_true")
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument(
        "--rebuild-manifest", action="store_true",
        help="Recreate dataset partitions instead of reusing dataset_manifest.csv."
    )
    return parser.parse_args()


def set_reproducibility(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        logging.warning("Could not enable deterministic TensorFlow operations.")


def configure_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(output_dir / "execution.log", encoding="utf-8"),
        ],
        force=True,
    )


def find_images(folder: Path) -> List[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
        and "mask" not in p.name.lower()
    )


def records_for_folder(folder: Path, label: str, source: str, split: str) -> List[dict]:
    return [
        {
            "image_path": str(p.resolve()),
            "label": label,
            "source": source,
            "source_split": split,
        }
        for p in find_images(folder)
    ]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_and_split_datasets(
    covid_root: Path,
    kaggle_root: Path,
    covid_test_size: float,
    covid_val_size: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not covid_root.is_dir():
        raise FileNotFoundError(f"COVID dataset root not found: {covid_root}")
    if not kaggle_root.is_dir():
        raise FileNotFoundError(f"Kaggle dataset root not found: {kaggle_root}")
    if not (
        0 < covid_test_size < 1
        and 0 < covid_val_size < 1
        and covid_test_size + covid_val_size < 1
    ):
        raise ValueError("COVID test/validation proportions must be positive and sum to less than 1.")

    covid_mapping = {
        "COVID": "COVID",
        "Lung_Opacity": "Lung_Opacity",
        "Normal": "Normal",
        "Viral Pneumonia": "Pneumonia",
    }
    covid_records: List[dict] = []
    for folder_name, label in covid_mapping.items():
        image_dir = covid_root / folder_name / "images"
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Missing image directory: {image_dir}")
        covid_records.extend(records_for_folder(
            image_dir, label, "COVID_Radiography", "unsplit"
        ))

    covid_df = pd.DataFrame(covid_records).drop_duplicates("image_path")
    if covid_df.empty:
        raise ValueError("No COVID Radiography images found.")
    if set(CLASSES) - set(covid_df["label"].unique()):
        raise ValueError("COVID Radiography dataset is missing one or more expected classes.")

    covid_trainval, covid_test = train_test_split(
        covid_df,
        test_size=covid_test_size,
        random_state=SEED,
        stratify=covid_df["label"],
    )
    relative_val = covid_val_size / (1.0 - covid_test_size)
    covid_train, covid_val = train_test_split(
        covid_trainval,
        test_size=relative_val,
        random_state=SEED,
        stratify=covid_trainval["label"],
    )

    kaggle_frames: Dict[str, pd.DataFrame] = {}
    kaggle_mapping = {"NORMAL": "Normal", "PNEUMONIA": "Pneumonia"}
    for split in ("train", "val", "test"):
        split_dir = kaggle_root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing Kaggle split: {split_dir}")
        rows: List[dict] = []
        for folder_name, label in kaggle_mapping.items():
            rows.extend(records_for_folder(
                split_dir / folder_name, label, "Kaggle_Pneumonia", split
            ))
        if not rows:
            raise ValueError(f"No images found in Kaggle split: {split_dir}")
        kaggle_frames[split] = pd.DataFrame(rows)

    partitions = {
        "train": pd.concat([covid_train, kaggle_frames["train"]], ignore_index=True),
        "validation": pd.concat([covid_val, kaggle_frames["val"]], ignore_index=True),
        "test": pd.concat([covid_test, kaggle_frames["test"]], ignore_index=True),
    }

    # Exclude exact-content duplicates across partitions (train takes precedence).
    seen_hashes: Dict[str, str] = {}
    cleaned = {}
    for partition_name, frame in partitions.items():
        kept = []
        for row in frame.itertuples(index=False):
            digest = sha256_file(Path(row.image_path))
            if digest in seen_hashes:
                logging.warning(
                    "Duplicate excluded from %s; already present in %s: %s",
                    partition_name, seen_hashes[digest], row.image_path
                )
                continue
            seen_hashes[digest] = partition_name
            kept.append(row._asdict())
        cleaned[partition_name] = pd.DataFrame(kept)

    train_df = cleaned["train"].reset_index(drop=True)
    val_df = cleaned["validation"].reset_index(drop=True)
    test_df = cleaned["test"].reset_index(drop=True)

    for name, frame in (("train", train_df), ("validation", val_df), ("test", test_df)):
        if frame.empty:
            raise ValueError(f"{name} partition is empty after duplicate checking.")
        missing = set(CLASSES) - set(frame["label"].unique())
        if missing:
            raise ValueError(f"{name} partition is missing classes: {sorted(missing)}")

    return train_df, val_df, test_df


def load_saved_manifest(path: Path):
    required = {"image_path", "label", "source", "source_split", "partition"}
    manifest = pd.read_csv(path)
    missing_columns = required - set(manifest.columns)
    if missing_columns:
        raise ValueError(f"Manifest missing columns: {sorted(missing_columns)}")
    if not set(manifest["partition"].unique()).issubset({"train", "validation", "test"}):
        raise ValueError("Manifest contains invalid partition names.")
    if not set(manifest["label"].unique()).issubset(set(CLASSES)):
        raise ValueError("Manifest contains unexpected labels.")

    missing_files = [p for p in manifest["image_path"] if not Path(p).is_file()]
    if missing_files:
        raise FileNotFoundError(
            f"{len(missing_files)} manifest images are missing. First: {missing_files[0]}"
        )

    result = []
    for partition in ("train", "validation", "test"):
        frame = manifest[manifest["partition"] == partition].drop(
            columns=["partition"]
        ).reset_index(drop=True)
        if frame.empty or set(CLASSES) - set(frame["label"].unique()):
            raise ValueError(f"Manifest partition '{partition}' is empty or missing classes.")
        result.append(frame)

    logging.info("Loaded existing dataset manifest: %s", path)
    return tuple(result)


def create_clahe() -> cv2.CLAHE:
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def preprocess_image(image_path: str, image_size: int, clahe: cv2.CLAHE) -> np.ndarray:
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Unable to read image: {image_path}")
    image = cv2.resize(
        image, (image_size, image_size), interpolation=cv2.INTER_AREA
    )
    enhanced = clahe.apply(image)
    rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
    return rgb.astype(np.float32)


def make_augmentation_pipeline() -> tf.keras.Sequential:
    return tf.keras.Sequential([
        RandomRotation(0.04, seed=SEED),
        RandomTranslation(0.05, 0.05, seed=SEED + 1),
        RandomZoom(0.10, seed=SEED + 2),
        RandomContrast(0.10, seed=SEED + 3),
    ], name="training_augmentation")


def augment_numpy_image(image: np.ndarray, augmentation: tf.keras.Sequential) -> np.ndarray:
    result = augmentation(tf.expand_dims(tf.convert_to_tensor(image), 0), training=True)
    return tf.clip_by_value(tf.squeeze(result, 0), 0.0, 255.0).numpy()


def make_tf_dataset(
    dataframe: pd.DataFrame,
    image_size: int,
    batch_size: int,
    clahe: cv2.CLAHE,
    shuffle: bool = False,
) -> tf.data.Dataset:
    paths = dataframe["image_path"].astype(str).to_numpy()
    labels = dataframe["label"].map(CLASS_TO_INDEX).to_numpy(dtype=np.int32)

    def generator():
        for path, label in zip(paths, labels):
            yield preprocess_image(path, image_size, clahe), label

    dataset = tf.data.Dataset.from_generator(
        generator,
        output_signature=(
            tf.TensorSpec((image_size, image_size, 3), tf.float32),
            tf.TensorSpec((), tf.int32),
        ),
    )
    if shuffle:
        dataset = dataset.shuffle(
            min(len(paths), 1024), seed=SEED, reshuffle_each_iteration=True
        )
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    options = tf.data.Options()
    options.experimental_deterministic = True
    return dataset.with_options(options)


def save_dataset_visualizations(
    train_df: pd.DataFrame, output_dir: Path, image_size: int, clahe: cv2.CLAHE
) -> None:
    counts = train_df["label"].value_counts().reindex(CLASSES, fill_value=0)
    plt.figure(figsize=(9, 5))
    sns.barplot(x=counts.index, y=counts.values)
    plt.title("Training Dataset Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(output_dir / "dataset_distribution.png", dpi=250)
    plt.close()

    sample_path = train_df.iloc[0]["image_path"]
    original = cv2.imread(sample_path, cv2.IMREAD_GRAYSCALE)
    if original is None:
        raise ValueError(f"Cannot read sample image: {sample_path}")
    original = cv2.resize(original, (image_size, image_size))
    enhanced = clahe.apply(original)
    rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(original, cmap="gray")
    axes[0].set_title("Original X-ray")
    axes[1].imshow(enhanced, cmap="gray")
    axes[1].set_title("After CLAHE")
    axes[2].imshow(rgb)
    axes[2].set_title("Processed RGB")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "CLAHE_comparison.png", dpi=250)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for ax, class_name in zip(axes.flat, CLASSES):
        subset = train_df[train_df["label"] == class_name]
        image = preprocess_image(subset.iloc[0]["image_path"], image_size, clahe)
        ax.imshow(image.astype(np.uint8))
        ax.set_title(class_name)
        ax.axis("off")
    fig.suptitle("Sample Chest X-ray Images")
    fig.tight_layout()
    fig.savefig(output_dir / "sample_images.png", dpi=250)
    plt.close(fig)


def save_augmentation_visualization(
    train_df: pd.DataFrame,
    image_size: int,
    clahe: cv2.CLAHE,
    augmentation: tf.keras.Sequential,
    output_dir: Path,
) -> None:
    image = preprocess_image(train_df.iloc[0]["image_path"], image_size, clahe)
    augmented = augment_numpy_image(image, augmentation)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(image.astype(np.uint8))
    axes[0].set_title("Original CLAHE Image")
    axes[1].imshow(augmented.astype(np.uint8))
    axes[1].set_title("Augmented Training Image")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "augmentation_comparison.png", dpi=250)
    plt.close(fig)


def build_cnn(image_size: int, learning_rate: float) -> Model:
    """Create a fresh transfer-learning DenseNet121 classifier."""
    inputs = Input(shape=(image_size, image_size, 3), name="input_image")
    x = make_augmentation_pipeline()(inputs)
    x = tf.keras.layers.Lambda(preprocess_input, name="preprocess_input")(x)

    backbone = DenseNet121(
        weights="imagenet",
        include_top=False,
        input_tensor=x,
    )
    backbone.trainable = False

    x = GlobalAveragePooling2D(name="global_average_pooling")(backbone.output)
    x = Dropout(0.35, name="dropout")(x)
    outputs = Dense(len(CLASSES), activation="softmax", name="predictions")(x)

    model = Model(inputs, outputs, name="DenseNet121_CNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_cnn(
    train_dataset: tf.data.Dataset,
    val_dataset: tf.data.Dataset,
    train_size: int,
    val_size: int,
    args: argparse.Namespace,
) -> Model:
    """Always build a new CNN; this function intentionally does not resume old runs."""
    best_path = args.output_dir / "densenet121_cnn_best.keras"
    final_path = args.output_dir / "densenet121_cnn_final.keras"
    fine_best_path = args.output_dir / "densenet121_finetuned_best.keras"

    # Remove only old CNN model/checkpoint artifacts, not the manifest or SVC cache.
    for path in (best_path, final_path, fine_best_path):
        if path.exists():
            path.unlink()
    for folder in (
        args.output_dir / "cnn_backup",
        args.output_dir / "finetune_backup",
    ):
        if folder.exists():
            shutil.rmtree(folder)

    logging.info("Building a NEW DenseNet121 CNN from ImageNet weights.")
    model = build_cnn(args.image_size, args.learning_rate)
    model.summary()

    steps_per_epoch = int(np.ceil(train_size / args.batch_size))
    validation_steps = int(np.ceil(val_size / args.batch_size))

    callbacks = [
        EarlyStopping(
            monitor="val_loss", patience=4,
            restore_best_weights=True, verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.3, patience=2,
            min_lr=1e-7, verbose=1,
        ),
        ModelCheckpoint(
            filepath=str(best_path), monitor="val_loss",
            save_best_only=True, verbose=1,
        ),
    ]

    model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps,
        callbacks=callbacks,
        verbose=1,
    )

    if args.fine_tune:
        logging.info("Starting optional DenseNet121 fine-tuning.")
        backbone = model.get_layer("densenet121")
        backbone.trainable = True
        for layer in backbone.layers[:-40]:
            layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=args.learning_rate * 0.01
            ),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=args.fine_tune_epochs,
            steps_per_epoch=steps_per_epoch,
            validation_steps=validation_steps,
            callbacks=[
                EarlyStopping(
                    monitor="val_loss", patience=3,
                    restore_best_weights=True, verbose=1,
                ),
                ModelCheckpoint(
                    filepath=str(fine_best_path), monitor="val_loss",
                    save_best_only=True, verbose=1,
                ),
            ],
            verbose=1,
        )

    model.save(final_path)
    logging.info("Final CNN model saved: %s", final_path)
    return model


def build_feature_extractor(image_size: int) -> Model:
    extractor = DenseNet121(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(image_size, image_size, 3),
    )
    extractor.trainable = False
    return extractor


def extract_features(
    dataframe: pd.DataFrame,
    extractor: Model,
    image_size: int,
    batch_size: int,
    clahe: cv2.CLAHE,
    augmentation: tf.keras.Sequential | None = None,
    augmentations_per_image: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    features, labels = [], []
    image_batch, label_batch = [], []

    def flush_batch():
        if not image_batch:
            return
        batch = preprocess_input(np.asarray(image_batch, dtype=np.float32))
        features.append(extractor.predict(batch, batch_size=batch_size, verbose=0))
        labels.extend(label_batch)
        image_batch.clear()
        label_batch.clear()

    for index, row in enumerate(dataframe.itertuples(index=False), start=1):
        image = preprocess_image(row.image_path, image_size, clahe)
        image_batch.append(image)
        label_batch.append(CLASS_TO_INDEX[row.label])

        if augmentation is not None:
            for _ in range(augmentations_per_image):
                image_batch.append(augment_numpy_image(image, augmentation))
                label_batch.append(CLASS_TO_INDEX[row.label])

        if len(image_batch) >= batch_size:
            flush_batch()
        if index % 500 == 0:
            logging.info("Feature extraction: %d/%d images", index, len(dataframe))

    flush_batch()
    if not features:
        raise ValueError("Feature extraction produced no features.")
    return np.concatenate(features), np.asarray(labels, dtype=np.int32)


def load_or_extract_svc_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    image_size: int,
    batch_size: int,
    clahe: cv2.CLAHE,
    augmentation: tf.keras.Sequential,
    augmentations_per_image: int,
    output_dir: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cache_path = output_dir / "svc_feature_cache.npz"
    manifest_data = pd.concat([
        train_df.assign(partition="train"),
        test_df.assign(partition="test"),
    ], ignore_index=True)
    manifest_hash = hashlib.sha256(
        manifest_data[["image_path", "label", "partition"]]
        .to_json(orient="values").encode("utf-8")
    ).hexdigest()
    cache_key = hashlib.sha256(
        (
            manifest_hash + str(image_size) + str(augmentations_per_image)
            + str(SEED) + "DenseNet121_ImageNet_CLAHE"
        ).encode("utf-8")
    ).hexdigest()

    if cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as cached:
                if str(cached["cache_key"].item()) == cache_key:
                    logging.info("Using cached SVC features.")
                    return (
                        cached["X_train"], cached["y_train"],
                        cached["X_test"], cached["y_test"],
                    )
        except Exception:
            logging.warning("SVC feature cache is invalid; rebuilding.")

    logging.info("Extracting DenseNet121 features for SVC.")
    extractor = build_feature_extractor(image_size)
    X_train, y_train = extract_features(
        train_df, extractor, image_size, batch_size, clahe,
        augmentation, augmentations_per_image,
    )
    X_test, y_test = extract_features(
        test_df, extractor, image_size, batch_size, clahe
    )
    np.savez_compressed(
        cache_path,
        X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test,
        cache_key=np.array(cache_key),
    )
    logging.info("SVC feature cache saved: %s", cache_path)
    return X_train, y_train, X_test, y_test


def evaluate_model(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    output_dir: Path,
) -> dict:
    label_ids = list(range(len(CLASSES)))
    prefix = model_name.lower().replace(" ", "_")
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(
        y_true, y_pred, labels=label_ids, average="macro", zero_division=0
    )
    recall = recall_score(
        y_true, y_pred, labels=label_ids, average="macro", zero_division=0
    )
    macro_f1 = f1_score(
        y_true, y_pred, labels=label_ids, average="macro", zero_division=0
    )
    report_text = classification_report(
        y_true, y_pred, labels=label_ids,
        target_names=CLASSES, zero_division=0,
    )
    logging.info("\\n%s\\n%s", model_name, report_text)

    report_dict = classification_report(
        y_true, y_pred, labels=label_ids,
        target_names=CLASSES, output_dict=True, zero_division=0,
    )
    pd.DataFrame(report_dict).T.to_csv(
        output_dir / f"{prefix}_classification_report.csv"
    )
    (output_dir / f"{prefix}_classification_report.txt").write_text(
        report_text, encoding="utf-8"
    )

    cm = confusion_matrix(y_true, y_pred, labels=label_ids)
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(
        output_dir / f"{prefix}_confusion_matrix.csv"
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASSES, yticklabels=CLASSES, ax=ax,
    )
    ax.set_title(f"Confusion Matrix - {model_name}")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    fig.tight_layout()
    fig.savefig(output_dir / f"{prefix}_confusion_matrix.png", dpi=250)
    plt.close(fig)

    y_binary = label_binarize(y_true, classes=label_ids)
    auc_by_class = {}
    fig, ax = plt.subplots(figsize=(9, 7))
    for i, class_name in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(y_binary[:, i], y_prob[:, i])
        class_auc = auc(fpr, tpr)
        auc_by_class[class_name] = float(class_auc)
        ax.plot(fpr, tpr, label=f"{class_name} (AUC = {class_auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", label="Random Classifier")
    ax.set_title(f"One-vs-Rest ROC Curves - {model_name}")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(output_dir / f"{prefix}_roc_curves.png", dpi=250)
    plt.close(fig)
    (output_dir / f"{prefix}_roc_auc.json").write_text(
        json.dumps(auc_by_class, indent=2), encoding="utf-8"
    )

    return {
        "Model": model_name,
        "Accuracy": float(accuracy),
        "Precision_macro": float(precision),
        "Recall_macro": float(recall),
        "F1_macro": float(macro_f1),
        "Macro_ROC_AUC": float(np.mean(list(auc_by_class.values()))),
    }


def evaluate_by_source(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    cnn_pred: np.ndarray,
    svc_pred: np.ndarray,
    output_dir: Path,
) -> None:
    results = []
    for source in test_df["source"].unique():
        indices = np.where(test_df["source"].to_numpy() == source)[0]
        source_true = y_true[indices]
        for model_name, predictions in (
            ("DenseNet121_CNN", cnn_pred),
            ("DenseNet121_SVC", svc_pred),
        ):
            source_pred = predictions[indices]
            metrics = {
                "Source": source,
                "Model": model_name,
                "Images": len(indices),
                "Accuracy": accuracy_score(source_true, source_pred),
                "Precision_macro": precision_score(
                    source_true, source_pred, average="macro", zero_division=0
                ),
                "Recall_macro": recall_score(
                    source_true, source_pred, average="macro", zero_division=0
                ),
                "F1_macro": f1_score(
                    source_true, source_pred, average="macro", zero_division=0
                ),
            }
            results.append(metrics)
            report = classification_report(
                source_true, source_pred,
                labels=list(range(len(CLASSES))),
                target_names=CLASSES, zero_division=0,
            )
            prefix = f"{source.lower()}_{model_name.lower()}"
            (output_dir / f"{prefix}_report.txt").write_text(
                report, encoding="utf-8"
            )
            cm = confusion_matrix(
                source_true, source_pred, labels=list(range(len(CLASSES)))
            )
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(
                cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES, ax=ax,
            )
            ax.set_title(f"{source} - {model_name}")
            ax.set_xlabel("Predicted Class")
            ax.set_ylabel("Actual Class")
            fig.tight_layout()
            fig.savefig(output_dir / f"{prefix}_confusion_matrix.png", dpi=250)
            plt.close(fig)

    pd.DataFrame(results).to_csv(
        output_dir / "source_wise_evaluation.csv", index=False
    )


def save_comparison(results: Sequence[dict], output_dir: Path) -> None:
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_dir / "model_comparison.csv", index=False)
    columns = [
        "Accuracy", "Precision_macro", "Recall_macro",
        "F1_macro", "Macro_ROC_AUC",
    ]
    ax = results_df.set_index("Model")[columns].plot(
        kind="bar", figsize=(11, 6), ylim=(0, 1), rot=0
    )
    ax.set_title("DenseNet121 CNN vs DenseNet121 + SVC")
    ax.set_ylabel("Score")
    ax.set_xlabel("Model")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_dir / "model_comparison.png", dpi=250)
    plt.close()


def main() -> None:
    args = parse_args()
    set_reproducibility(SEED)
    configure_logging(args.output_dir)
    logging.info("TensorFlow version: %s", tf.__version__)

    if tf.__version__.split(".")[:2] != ["2", "16"]:
        logging.warning("Script targeted for TensorFlow 2.16.x; found %s", tf.__version__)

    manifest_path = args.output_dir / "dataset_manifest.csv"
    if manifest_path.exists() and not args.rebuild_manifest:
        train_df, val_df, test_df = load_saved_manifest(manifest_path)
    else:
        logging.info("Creating dataset partitions and checking exact duplicates.")
        train_df, val_df, test_df = load_and_split_datasets(
            args.covid_root, args.kaggle_root,
            args.covid_test_size, args.covid_val_size,
        )
        manifest = pd.concat([
            train_df.assign(partition="train"),
            val_df.assign(partition="validation"),
            test_df.assign(partition="test"),
        ], ignore_index=True)
        manifest.to_csv(manifest_path, index=False)
        logging.info("Dataset manifest saved: %s", manifest_path)

    for name, frame in (
        ("Train", train_df), ("Validation", val_df), ("Test", test_df)
    ):
        logging.info(
            "%s: %d images\\n%s", name, len(frame),
            frame["label"].value_counts().reindex(CLASSES, fill_value=0),
        )

    clahe = create_clahe()
    save_dataset_visualizations(train_df, args.output_dir, args.image_size, clahe)

    train_dataset = make_tf_dataset(
        train_df, args.image_size, args.batch_size, clahe, shuffle=True
    )
    val_dataset = make_tf_dataset(
        val_df, args.image_size, args.batch_size, clahe, shuffle=False
    )
    test_dataset = make_tf_dataset(
        test_df, args.image_size, args.batch_size, clahe, shuffle=False
    )
    y_test = test_df["label"].map(CLASS_TO_INDEX).to_numpy(dtype=np.int32)

    augmentation = make_augmentation_pipeline()
    save_augmentation_visualization(
        train_df, args.image_size, clahe, augmentation, args.output_dir
    )

    # CNN: fresh transfer-learning model, no previous CNN checkpoint is loaded.
    logging.info("Starting fresh DenseNet121 CNN training.")
    cnn_model = train_cnn(
        train_dataset, val_dataset, len(train_df), len(val_df), args
    )
    cnn_prob = cnn_model.predict(test_dataset, verbose=1)
    cnn_pred = np.argmax(cnn_prob, axis=1)
    cnn_metrics = evaluate_model(
        "DenseNet121 CNN", y_test, cnn_pred, cnn_prob, args.output_dir
    )

    # SVC uses frozen ImageNet DenseNet121 features, with training-only augmentation.
    X_train, y_train, X_test, y_svc_test = load_or_extract_svc_features(
        train_df, test_df, args.image_size, args.batch_size,
        clahe, augmentation, args.augmentations_per_image, args.output_dir,
    )
    if not np.array_equal(y_svc_test, y_test):
        raise RuntimeError("SVC test labels do not align with the shared test set.")

    svc_model = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(
            kernel="rbf", C=args.svc_c, gamma="scale",
            class_weight="balanced", probability=True, random_state=SEED,
        )),
    ])
    logging.info("Training RBF SVC.")
    svc_model.fit(X_train, y_train)

    svc_classes = svc_model.named_steps["svc"].classes_
    if list(svc_classes) != list(range(len(CLASSES))):
        raise ValueError(f"SVC training classes are incomplete: {svc_classes}")

    svc_prob = svc_model.predict_proba(X_test)
    svc_pred = svc_model.predict(X_test).astype(np.int32)
    svc_metrics = evaluate_model(
        "DenseNet121 + SVC", y_test, svc_pred, svc_prob, args.output_dir
    )

    joblib.dump(svc_model, args.output_dir / "densenet121_svc_pipeline.joblib")
    np.save(args.output_dir / "class_labels.npy", np.asarray(CLASSES))

    predictions = test_df[
        ["image_path", "source", "source_split", "label"]
    ].copy()
    predictions["actual_index"] = y_test
    predictions["cnn_predicted"] = [CLASSES[i] for i in cnn_pred]
    predictions["svc_predicted"] = [CLASSES[i] for i in svc_pred]
    for i, class_name in enumerate(CLASSES):
        predictions[f"cnn_probability_{class_name}"] = cnn_prob[:, i]
        predictions[f"svc_probability_{class_name}"] = svc_prob[:, i]
    predictions.to_csv(
        args.output_dir / "test_predictions_both_models.csv", index=False
    )

    evaluate_by_source(
        test_df, y_test, cnn_pred, svc_pred, args.output_dir
    )
    save_comparison([cnn_metrics, svc_metrics], args.output_dir)

    logging.info(
        "Completed. Models, metrics, reports and figures saved in: %s",
        args.output_dir.resolve(),
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logging.exception("Project execution failed: %s", exc)
        raise
