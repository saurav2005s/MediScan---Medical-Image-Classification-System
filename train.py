import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50, EfficientNetB0
from src.utils import make_datasets, IMG_SIZE, CLASS_NAMES, save_json

def build_model(model_name, dropout=0.35):
    name = model_name.lower()

    if name == "resnet50":
        base = ResNet50(weights="imagenet", include_top=False, input_shape=(*IMG_SIZE, 3))
    elif name == "efficientnetb0":
        base = EfficientNetB0(weights="imagenet", include_top=False, input_shape=(*IMG_SIZE, 3))
    else:
        raise ValueError("model must be resnet50 or efficientnetb0")

    base.trainable = False

    augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.10),
        layers.RandomContrast(0.10),
    ], name="augmentation")

    inputs = layers.Input(shape=(*IMG_SIZE, 3))
    x = augmentation(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs, outputs)
    return model, base

def compile_model(model, lr):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["resnet50", "efficientnetb0"], default="resnet50")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--data-dir", default="data/processed")
    args = ap.parse_args()

    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)

    train_ds, val_ds, _ = make_datasets(args.data_dir, args.batch_size, args.model)
    model, base = build_model(args.model)
    compile_model(model, 1e-3)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            f"models/{args.model}_best.keras",
            monitor="val_auc", mode="max", save_best_only=True
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.2, patience=2, min_lr=1e-7
        ),
        tf.keras.callbacks.CSVLogger(f"reports/{args.model}_training.csv"),
    ]

    # Stage 1: classifier head
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=max(1, args.epochs // 2), callbacks=callbacks)

    # Stage 2: gradual unfreezing
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    compile_model(model, 1e-5)

    h2 = model.fit(
        train_ds,
        validation_data=val_ds,
        initial_epoch=len(h1.history["loss"]),
        epochs=args.epochs,
        callbacks=callbacks
    )

    history = {}
    for key in set(h1.history) | set(h2.history):
        history[key] = h1.history.get(key, []) + h2.history.get(key, [])
    save_json(history, f"reports/{args.model}_history.json")

    model.save(f"models/{args.model}_final.keras")
    print(f"Saved models/{args.model}_best.keras and {args.model}_final.keras")

if __name__ == "__main__":
    main()
