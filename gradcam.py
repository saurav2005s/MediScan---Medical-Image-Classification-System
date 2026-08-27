import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf
import cv2
from PIL import Image
from src.utils import IMG_SIZE, get_preprocess, CLASS_NAMES

def find_last_conv(model):
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
        # Functional application models can expose nested layers.
        if hasattr(layer, "layers"):
            for sub in reversed(layer.layers):
                if isinstance(sub, tf.keras.layers.Conv2D):
                    return sub.name
    raise ValueError("No Conv2D layer found.")

def gradcam(model, image_tensor, layer_name):
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image_tensor)
        loss = predictions[:, 0]
    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(1, 2))
    conv_outputs = conv_outputs[0]
    pooled_grads = pooled_grads[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap) + 1e-8
    return heatmap.numpy()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--output", default="reports/gradcam/gradcam.jpg")
    args = ap.parse_args()

    model_name = "efficientnetb0" if "efficientnet" in args.model.lower() else "resnet50"
    preprocess = get_preprocess(model_name)

    original = Image.open(args.image).convert("RGB")
    resized = original.resize(IMG_SIZE)
    arr = np.asarray(resized).astype("float32")
    x = preprocess(np.expand_dims(arr, 0))

    model = tf.keras.models.load_model(args.model)
    layer_name = find_last_conv(model)
    heatmap = gradcam(model, x, layer_name)

    pred = float(model.predict(x, verbose=0)[0][0])
    label = CLASS_NAMES[1] if pred >= 0.5 else CLASS_NAMES[0]
    confidence = pred if pred >= 0.5 else 1 - pred

    heatmap = cv2.resize(heatmap, IMG_SIZE)
    heat_uint8 = np.uint8(255 * heatmap)
    colored = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
    base = cv2.cvtColor(np.asarray(resized), cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(base, 0.60, colored, 0.40, 0)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), overlay)
    print(f"Prediction: {label} ({confidence*100:.2f}%)")
    print(f"Grad-CAM saved to: {out}")

if __name__ == "__main__":
    main()
