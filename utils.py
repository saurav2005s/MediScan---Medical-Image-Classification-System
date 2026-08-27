from pathlib import Path
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess

IMG_SIZE = (224, 224)
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

def get_preprocess(model_name):
    if model_name.lower() == "resnet50":
        return resnet_preprocess
    return lambda x: x  # EfficientNetB0 includes its own rescaling.

def make_datasets(data_dir="data/processed", batch_size=32, model_name="resnet50"):
    data_dir = Path(data_dir)
    preprocess = get_preprocess(model_name)

    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir / "train",
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=True,
        seed=42
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir / "val",
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=False
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir / "test",
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=False
    )

    def prep(images, labels):
        images = tf.cast(images, tf.float32)
        images = preprocess(images)
        return images, labels

    autotune = tf.data.AUTOTUNE
    return (
        train_ds.map(prep, num_parallel_calls=autotune).prefetch(autotune),
        val_ds.map(prep, num_parallel_calls=autotune).prefetch(autotune),
        test_ds.map(prep, num_parallel_calls=autotune).prefetch(autotune),
    )

def save_json(data, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
