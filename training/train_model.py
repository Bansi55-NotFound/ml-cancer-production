import yaml
import joblib
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix


def load_config():
    """Load project configuration from YAML file."""
    project_root = Path(__file__).resolve().parents[1]
    config_path = project_root / "config" / "config.yaml"

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    return config


def load_raw_data(data_path) -> pd.DataFrame:
    """Load raw dataset from CSV file."""
    return pd.read_csv(data_path)


def validate_data(df: pd.DataFrame):
    """Basic data validation."""
    if df.empty:
        raise ValueError("Dataset is empty")

    if df.isnull().sum().sum() > 0:
        raise ValueError("Dataset contains missing values")

    print("✅ Data validation passed")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")


def preprocess_and_split(df: pd.DataFrame, config: dict):
    """Split into train/test and save as processed CSV."""
    target_column = "target"

    X = df.drop(columns=[target_column])
    y = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"],
        stratify=y,
    )

    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)

    project_root = Path(__file__).resolve().parents[1]

    train_path = project_root / config["data"]["processed_train_path"]
    test_path = project_root / config["data"]["processed_test_path"]
    train_path.parent.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print("✅ Preprocessing & split saved")
    print(f"Train shape: {train_df.shape}")
    print(f"Test shape: {test_df.shape}")


def load_processed_data(config: dict):
    """Load train/test processed datasets."""
    project_root = Path(__file__).resolve().parents[1]

    train_path = project_root / config["data"]["processed_train_path"]
    test_path = project_root / config["data"]["processed_test_path"]

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    return train_df, test_df


def train_pipeline(train_df: pd.DataFrame):
    """Train ML pipeline."""
    target_column = "target"

    X_train = train_df.drop(columns=[target_column])
    y_train = train_df[target_column]

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=200))
    ])

    pipeline.fit(X_train, y_train)
    print("✅ Model training completed")

    return pipeline


def evaluate_model(model, test_df: pd.DataFrame):
    """Evaluate model performance."""
    target_column = "target"

    X_test = test_df.drop(columns=[target_column])
    y_test = test_df[target_column]

    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    cm = confusion_matrix(y_test, preds)

    print("✅ Evaluation completed")
    print(f"Accuracy: {acc:.4f}")
    print("Confusion Matrix:")
    print(cm)


def save_model(model, config: dict):
    """Save trained pipeline."""
    project_root = Path(__file__).resolve().parents[1]
    model_path = project_root / config["model"]["save_path"]
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)
    print(f"✅ Model saved at: {model_path}")


def main():
    config = load_config()
    project_root = Path(__file__).resolve().parents[1]

    # STEP A: create processed data if not present
    raw_data_path = project_root / config["data"]["raw_path"]
    df = load_raw_data(raw_data_path)
    validate_data(df)
    preprocess_and_split(df, config)

    # STEP B: train
    train_df, test_df = load_processed_data(config)
    model = train_pipeline(train_df)

    # STEP C: evaluate
    evaluate_model(model, test_df)

    # STEP D: save
    save_model(model, config)


if __name__ == "__main__":
    main()
