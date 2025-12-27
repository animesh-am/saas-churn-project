import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV


DATA_PATH = "data/processed/features.parquet"
MODEL_PATH = "models/churn_model.pkl"

def train():
    df = pd.read_parquet(DATA_PATH)

    X = df.drop(columns=["churn"])
    y = df["churn"]

    categorical_cols = ["plan", "country", "org_size"]
    numerical_cols = [c for c in X.columns if c not in categorical_cols + ["user_id"]]

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", "passthrough", numerical_cols),
        ]
    )

    base_model = Pipeline(
    steps=[
        ("prep", preprocessor),
        ("model", LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=42
        )),
        ]
    )

    calibrated_model = CalibratedClassifierCV(
        base_model,
        method="isotonic",
        cv=3
    )

    calibrated_model.fit(X_train, y_train)
    joblib.dump(calibrated_model, MODEL_PATH)

if __name__ == "__main__":
    train()
