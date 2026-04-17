# src/preprocessing.py

import pandas as pd
from sklearn.preprocessing import StandardScaler


def split_per_building(df: pd.DataFrame, target: str):
    train_list, val_list, test_list = [], [], []

    for b in df["building_idx"].unique():
        df_b = df[df["building_idx"] == b].reset_index(drop=True)

        N = len(df_b)
        train_end = int(0.8 * N)
        val_end = int(0.9 * N)

        train_list.append(df_b.iloc[:train_end])
        val_list.append(df_b.iloc[train_end:val_end])
        test_list.append(df_b.iloc[val_end:])

    train_df = pd.concat(train_list)
    val_df   = pd.concat(val_list)
    test_df  = pd.concat(test_list)

    y_train = train_df[target]
    y_val   = val_df[target]
    y_test  = test_df[target]

    X_train = train_df.drop(columns=[target])
    X_val   = val_df.drop(columns=[target])
    X_test  = test_df.drop(columns=[target])

    return X_train, X_val, X_test, y_train, y_val, y_test


def scale_features(X_train, X_val, X_test):
    num_cols = [c for c in X_train.columns if c != "building_idx"]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train[num_cols])
    X_val_scaled   = scaler.transform(X_val[num_cols])
    X_test_scaled  = scaler.transform(X_test[num_cols])

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler
