import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.impute import SimpleImputer


DATA_PATH = "data/heart.csv"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "heart_model.pkl")


def load_data(path: str):
    print("[INFO] Loading dataset...")
    df = pd.read_csv(path)

    # Convert num column 0–4 → binary
    print("[INFO] Converting 'num' to binary (0/1)...")
    df["target"] = df["num"].apply(lambda x: 1 if x > 0 else 0)

    # Drop columns not needed
    df = df.drop(["num", "id", "dataset"], axis=1)

    categorical_cols = df.select_dtypes(include=["object", "bool"]).columns.tolist()
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != "target"]

    print("[INFO] Categorical columns:", categorical_cols)
    print("[INFO] Numeric columns:", numeric_cols)

    X = df.drop("target", axis=1)
    y = df["target"]

    return X, y, categorical_cols, numeric_cols


def build_models(categorical_cols, numeric_cols):
    """Preprocessing + model pipelines with missing value handling."""

    # Preprocessing for Logistic Regression (impute + scale + encode)
    preprocessor_lr = ColumnTransformer(
        transformers=[
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]), categorical_cols),

            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), numeric_cols)
        ]
    )

    # Preprocessing for RandomForest (RF doesn't need scaling)
    preprocessor_rf = ColumnTransformer(
        transformers=[
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]), categorical_cols),

            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median"))
            ]), numeric_cols)
        ]
    )

    log_reg_model = Pipeline([
        ("preprocess", preprocessor_lr),
        ("clf", LogisticRegression(max_iter=2000, random_state=42))
    ])

    rf_model = Pipeline([
        ("preprocess", preprocessor_rf),
        ("clf", RandomForestClassifier(
            n_estimators=300,
            random_state=42
        ))
    ])

    return log_reg_model, rf_model


def evaluate_model(model, X_train, X_test, y_train, y_test, name):
    print(f"\n[INFO] Training {name}...")
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)

    print(f"\n===== {name} Results =====")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(classification_report(y_test, preds))

    return acc, f1, model


def main():

    X, y, categorical_cols, numeric_cols = load_data(DATA_PATH)

    print("[INFO] Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("[INFO] Building models...")
    log_reg_model, rf_model = build_models(categorical_cols, numeric_cols)

    # Train & evaluate LR
    log_acc, log_f1, log_reg_trained = evaluate_model(
        log_reg_model, X_train, X_test, y_train, y_test, "Logistic Regression"
    )

    # Train & evaluate RF
    rf_acc, rf_f1, rf_trained = evaluate_model(
        rf_model, X_train, X_test, y_train, y_test, "Random Forest"
    )

    # Choose best (by F1-score)
    if rf_f1 > log_f1:
        best_model = rf_trained
        best_name = "Random Forest"
        best_acc, best_f1 = rf_acc, rf_f1
    else:
        best_model = log_reg_trained
        best_name = "Logistic Regression"
        best_acc, best_f1 = log_acc, log_f1

    print(f"\n[INFO] Best Model: {best_name}")
    print(f"[INFO] Accuracy: {best_acc:.4f}, F1-score: {best_f1:.4f}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)

    print(f"[INFO] Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
