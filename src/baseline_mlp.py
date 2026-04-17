# src/baseline_mlp.py

import json
import numpy as np
import tensorflow as tf
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

from data_loading import load_and_merge_data
from preprocessing import split_per_building, scale_features


def run_baseline_mlp(data_path, output_dir):
    df = load_and_merge_data(data_path)

    X_train, X_val, X_test, y_train, y_val, y_test = split_per_building(
        df, target="heating_demand"
    )

    X_train_scaled, X_val_scaled, X_test_scaled, _ = scale_features(
        X_train, X_val, X_test
    )

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X_train_scaled.shape[1],)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1)
    ])

    model.compile(optimizer="adam", loss="mse", metrics=["mae"])

    model.fit(
        X_train_scaled, y_train,
        validation_data=(X_val_scaled, y_val),
        epochs=50,
        batch_size=256,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)],
        verbose=1
    )

    y_pred = model.predict(X_test_scaled).flatten()

    metrics = {
        "MAE": float(mean_absolute_error(y_test, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred)))
    }

    out = Path(output_dir)
    (out / "model").mkdir(parents=True, exist_ok=True)

    with open(out / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    model.save(out / "model" / "model.keras")


if __name__ == "__main__":
    run_baseline_mlp(
        data_path="data/raw/vt_chittenden_county_neighborhood",
        output_dir="experiments/baseline_mlp"
    )