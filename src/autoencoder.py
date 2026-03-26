"""
autoencoder.py — Shallow Keras Autoencoder for Anomaly Detection
================================================================

A lightweight autoencoder designed for edge deployment:
  - Small hidden layers (32–64 units)
  - Small latent dimension (4–16)
  - Convert to TFLite for minimal footprint

Anomaly score = reconstruction error (MSE per sample).
"""

import os
import numpy as np


def build_shallow_ae(input_dim, latent_dim=8):
    """
    Build a shallow autoencoder model.

    Architecture:
      Input(input_dim) -> Dense(max(32, input_dim*2), relu)
                       -> Dense(latent_dim, relu)
                       -> Dense(max(32, input_dim*2), relu)
                       -> Dense(input_dim, linear)

    Parameters
    ----------
    input_dim : int — number of input features
    latent_dim : int — bottleneck dimension

    Returns
    -------
    keras.Model — compiled autoencoder
    """
    import tensorflow as tf
    from tensorflow.keras import layers, models

    hidden_dim = max(32, input_dim * 2)

    inp = layers.Input(shape=(input_dim,))
    x = layers.Dense(hidden_dim, activation="relu")(inp)
    x = layers.Dense(latent_dim, activation="relu")(x)
    x = layers.Dense(hidden_dim, activation="relu")(x)
    out = layers.Dense(input_dim, activation="linear")(x)

    model = models.Model(inp, out, name="shallow_autoencoder")
    model.compile(optimizer="adam", loss="mse")
    return model


def ae_anomaly_scores(model, X):
    """
    Compute reconstruction error (MSE) per sample.

    Higher MSE → more anomalous.
    """
    X_pred = model.predict(X, verbose=0)
    mse = np.mean((X - X_pred) ** 2, axis=1)
    return mse


def convert_to_tflite(model_path, tflite_path=None):
    """
    Convert a saved Keras model to TFLite format.

    Parameters
    ----------
    model_path : str — path to saved .h5 Keras model
    tflite_path : str — output TFLite model path

    Returns
    -------
    str — path to saved TFLite model
    """
    import tensorflow as tf

    if tflite_path is None:
        tflite_path = model_path.replace(".h5", ".tflite")

    model = tf.keras.models.load_model(model_path)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    # Optional: quantize to int8 for minimal size
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    tflite_model = converter.convert()

    os.makedirs(os.path.dirname(tflite_path) or ".", exist_ok=True)
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)

    original_size = os.path.getsize(model_path) / 1024
    tflite_size = os.path.getsize(tflite_path) / 1024
    print(f"Converted {model_path} ({original_size:.1f} KB) -> {tflite_path} ({tflite_size:.1f} KB)")
    print(f"Size reduction: {(1 - tflite_size / original_size) * 100:.1f}%")

    return tflite_path


def infer_tflite(tflite_path, X):
    """
    Run inference using a TFLite model.

    Returns reconstruction output.
    """
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    results = []
    for sample in X:
        input_data = np.array([sample], dtype=np.float32)
        interpreter.set_tensor(input_details[0]["index"], input_data)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]["index"])
        results.append(output[0])

    return np.array(results)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Autoencoder utilities")
    ap.add_argument("--convert", help="Path to Keras .h5 model to convert to TFLite")
    ap.add_argument("--output", default=None, help="Output TFLite path")
    args = ap.parse_args()

    if args.convert:
        convert_to_tflite(args.convert, args.output)
    else:
        # Demo: build and summarize
        model = build_shallow_ae(input_dim=12, latent_dim=8)
        model.summary()
