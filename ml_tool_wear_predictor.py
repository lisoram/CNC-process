# ml_tool_wear_predictor.py
import pandas as pd
import numpy as np
import glob
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

# ------------------------------
# 1. Load Dataset
# ------------------------------
# Path to your unzipped NASA Milling dataset folder
DATA_PATH = r"R:\desktop\cnc process\Milling_unzipped\Milling"

# Collect all .txt files
all_files = glob.glob(DATA_PATH + "/*.txt")

dfs = []
for f in all_files:
    try:
        df_temp = pd.read_csv(f, sep=r"\s+", engine="python")  # whitespace-separated
        dfs.append(df_temp)
    except Exception as e:
        print(f"Could not read {f}: {e}")

# Merge into one dataframe
df = pd.concat(dfs, ignore_index=True)
print("Dataset loaded. Shape:", df.shape)
print("Columns:", df.columns.tolist())

# ------------------------------
# 2. Preprocess Data
# ------------------------------
# Drop non-numeric identifiers
df = df.drop(columns=["case", "run"], errors="ignore")

# Handle categorical "material" if it's not numeric
if "material" in df.columns and df["material"].dtype == "object":
    df = pd.get_dummies(df, columns=["material"])

# Features and target
X = df.drop(columns=["VB"])
y = df["VB"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------
# 3. Train Model
# ------------------------------
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f"✅ Model trained. Test MSE: {mse:.4f}")

# ------------------------------
# 4. Recommendation Function
# ------------------------------
def recommend_parameters(feed, DOC, material, time=10):
    # Base row
    row = {
        "feed": feed,
        "DOC": DOC,
        "time": time,
        "smcAC": 0, "smcDC": 0,
        "vib_table": 0, "vib_spindle": 0,
        "AE_table": 0, "AE_spindle": 0
    }

    # Handle one-hot materials
    for col in X.columns:
        if col.startswith("material_"):
            row[col] = 1 if col == f"material_{material}" else 0

    # Fill missing features
    for col in X.columns:
        if col not in row:
            row[col] = 0

    # Predict tool wear
    input_df = pd.DataFrame([row])
    predicted_vb = model.predict(input_df)[0]

    # Safe if VB < 0.3mm (end of tool life threshold)
    safe = predicted_vb < 0.3
    return {
        "feed": feed,
        "DOC": DOC,
        "material": material,
        "time": time,
        "predicted_VB": float(predicted_vb),
        "safe": bool(safe)
    }

# ------------------------------
# 5. Example Usage
# ------------------------------
if __name__ == "__main__":
    rec = recommend_parameters(feed=0.2, DOC=0.5, material="steel", time=5)
    print("Recommendation:", rec)
