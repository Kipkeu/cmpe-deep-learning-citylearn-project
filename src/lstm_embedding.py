import json
import numpy as np
import pandas as pd
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, models, Input
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ---------------------------------------------------------
# CONFIG
# ---------------------------------------------------------
DATA_PATH = Path("data/raw/vt_chittenden_county_neighborhood")
OUTPUT_DIR = Path("experiments/lstm_embedding")

HEATING_COL = "heating_demand"
WINDOW = 24
EMBED_DIM = 16
BATCH_SIZE = 256
EPOCHS = 50
LR = 1e-4


# ---------------------------------------------------------
# DATA LOADING & MERGING
# ---------------------------------------------------------
def load_and_merge_data(data_path: Path) -> pd.DataFrame:
    building_files = list(data_path.glob("resstock-amy2018-2021-release-1-*.csv"))
    dfs = []

    for f in building_files:
        df = pd.read_csv(f)
        df["building_id"] = f.stem
        dfs.append(df)

    full_df = pd.concat(dfs, ignore_index=True)

    weather_df = pd.read_csv(data_path / "weather.csv")
    n_buildings = full_df["building_id"].nunique()
    weather_repeated = pd.concat([weather_df] * n_buildings, ignore_index=True)

    full_df = pd.concat(
        [full_df.reset_index(drop=True),
         weather_repeated.reset_index(drop=True)],
        axis=1
    )

    full_df["building_idx"] = full_df["building_id"].astype("category").cat.codes
    full_df = full_df.drop(columns=["building_id"])

    return full_df


# ---------------------------------------------------------
# PER‑BUILDING SPLIT
# ---------------------------------------------------------
def split_per_building(df: pd.DataFrame):
    train_list, val_list, test_list = [], [], []

    for b in df["building_idx"].unique():
        df_b = df[df["building_idx"] == b].reset_index(drop=True)

        n = len(df_b)
        train_end = int(0.8 * n)
        val_end = int(0.9 * n)

        train_list.append(df_b.iloc[:train_end])
        val_list.append(df_b.iloc[train_end:val_end])
        test_list.append(df_b.iloc[val_end:])

    return (
        pd.concat(train_list, ignore_index=True),
        pd.concat(val_list, ignore_index=True),
        pd.concat(test_list, ignore_index=True),
    )


# ---------------------------------------------------------
# WINDOW CREATION (PER BUILDING, SAFE)
# ---------------------------------------------------------
def make_windows(df, num_cols, scaler, y_mean, y_std, window):
    X_seq, X_bld, y_out = [], [], []

    for b in df["building_idx"].unique():
        df_b = df[df["building_idx"] == b].reset_index(drop=True)

        X_b = scaler.transform(df_b[num_cols])
        b_b = df_b["building_idx"].values
        y_b = (df_b[HEATING_COL] - y_mean) / y_std

        for i in range(window, len(df_b)):
            X_seq.append(X_b[i-window:i])
            X_bld.append(b_b[i])
            y_out.append(y_b.iloc[i])

    return np.array(X_seq), np.array(X_bld), np.array(y_out)


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "plots").mkdir(exist_ok=True)
    (OUTPUT_DIR / "model").mkdir(exist_ok=True)

    df = load_and_merge_data(DATA_PATH)
    train_df, val_df, test_df = split_per_building(df)

    num_cols = [c for c in train_df.columns if c not in [HEATING_COL, "building_idx"]]

    scaler = StandardScaler()
    scaler.fit(train_df[num_cols])

    y_mean = train_df[HEATING_COL].mean()
    y_std = train_df[HEATING_COL].std()

    X_train, b_train, y_train = make_windows(train_df, num_cols, scaler, y_mean, y_std, WINDOW)
    X_val,   b_val,   y_val   = make_windows(val_df,   num_cols, scaler, y_mean, y_std, WINDOW)
    X_test,  b_test,  y_test  = make_windows(test_df,  num_cols, scaler, y_mean, y_std, WINDOW)

    n_features = X_train.shape[2]
    n_buildings = df["building_idx"].nunique()

    # -----------------------------------------------------
    # MODEL
    # -----------------------------------------------------
    seq_input = Input(shape=(WINDOW, n_features))
    bld_input = Input(shape=(1,))

    embed = layers.Embedding(n_buildings, EMBED_DIM)(bld_input)
    embed = layers.Flatten()(embed)

    x = layers.LSTM(16, dropout=0.2, recurrent_dropout=0.2)(seq_input)
    x = layers.Concatenate()([x, embed])
    x = layers.Dense(32, activation="relu")(x)
    out = layers.Dense(1)(x)

    model = models.Model([seq_input, bld_input], out)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR),
        loss="mse",
        metrics=["mae"]
    )

    # -----------------------------------------------------
    # TRAIN
    # -----------------------------------------------------
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5
        )
    ]

    history = model.fit(
        [X_train, b_train], y_train,
        validation_data=([X_val, b_val], y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )

    # -----------------------------------------------------
    # EVALUATION
    # -----------------------------------------------------
    y_pred_scaled = model.predict([X_test, b_test]).flatten()
    y_pred = y_pred_scaled * y_std + y_mean
    y_true = y_test * y_std + y_mean

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    metrics = {
        "model": "lstm_embedding",
        "window": WINDOW,
        "test_MAE": float(mae),
        "test_RMSE": float(rmse)
    }

    with open(OUTPUT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    pd.DataFrame({"y_true": y_true, "y_pred": y_pred}).to_csv(
        OUTPUT_DIR / "predictions_test.csv", index=False
    )

    model.save(OUTPUT_DIR / "model" / "model.keras")

    print("Embedding LSTM finished.")
    print(metrics)


if __name__ == "__main__":
    main()