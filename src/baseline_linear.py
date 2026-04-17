# ===============================
# CELL 3 — Baseline: Linear Regression
# ===============================

MODEL_NAME = "baseline_linear"
EXP_DIR = EXPERIMENTS_ROOT / MODEL_NAME
PLOTS_DIR = EXP_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

HEATING_COL = "heating_demand"

# ----- Per‑building time split -----
train_list, val_list, test_list = [], [], []

for b in full_df["building_idx"].unique():
    df_b = full_df[full_df["building_idx"] == b].reset_index(drop=True)

    N = len(df_b)
    train_end = int(0.8 * N)
    val_end   = int(0.9 * N)

    train_list.append(df_b.iloc[:train_end])
    val_list.append(df_b.iloc[train_end:val_end])
    test_list.append(df_b.iloc[val_end:])

train_df = pd.concat(train_list)
test_df  = pd.concat(test_list)

# ----- Features & target -----
y_train = train_df[HEATING_COL]
y_test  = test_df[HEATING_COL]

X_train = train_df.drop(columns=[HEATING_COL])
X_test  = test_df.drop(columns=[HEATING_COL])

num_cols = [c for c in X_train.columns if c != "building_idx"]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train[num_cols])
X_test_scaled  = scaler.transform(X_test[num_cols])

# ----- Train model -----
model = LinearRegression()
model.fit(X_train_scaled, y_train)

y_test_pred = model.predict(X_test_scaled)

# ----- Metrics -----
metrics = {
    "model": MODEL_NAME,
    "test_MAE": float(mean_absolute_error(y_test, y_test_pred)),
    "test_RMSE": float(np.sqrt(mean_squared_error(y_test, y_test_pred)))
}

with open(EXP_DIR / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

# ----- Save predictions -----
pd.DataFrame({
    "y_true": y_test.values,
    "y_pred": y_test_pred
}).to_csv(EXP_DIR / "predictions_test.csv", index=False)

# ----- Plots -----
plt.figure(figsize=(10,4))
plt.plot(y_test.values[:300], label="Actual")
plt.plot(y_test_pred[:300], label="Predicted")
plt.legend(); plt.grid()
plt.savefig(PLOTS_DIR / "timeseries.png", dpi=300)
plt.close()

plt.figure(figsize=(5,5))
plt.scatter(y_test, y_test_pred, s=3, alpha=0.4)
plt.grid()
plt.savefig(PLOTS_DIR / "scatter.png", dpi=300)
plt.close()

plt.figure(figsize=(10,4))
plt.plot(y_test.values[:500] - y_test_pred[:500])
plt.grid()
plt.savefig(PLOTS_DIR / "residuals.png", dpi=300)
plt.close()

print("Baseline Linear Regression complete.")
print("Saved to:", EXP_DIR)