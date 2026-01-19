import pandas as pd
import  yaml
from pathlib import Path
from sklearn.model_selection import train_test_split



def load_config():
    """ Load project configuration from YAML file"""
    project_root = Path(__file__).resolve().parents[1]
    config_path = project_root / "config" / "config.yaml"

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config

def load_raw_data(data_path: str) -> pd.DataFrame:
    """Load raw dataset from CSV file"""
    df = pd.read_csv(data_path)
    return df

def validate_data(df: pd.DataFrame) :
    if df.empty :
        raise ValueError("Empty dataset")

    if df.isnull().sum().sum() > 0 :
        raise ValueError("Dataset contains missing values")

    print("✅ Data validation passed")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

#Add preprocessing function
def preprocess_and_split(df: pd.DataFrame, config: dict):
    """
    Split data into train and test sets and save them to disk.
    Separates features (X) and target (y)

    Splits data into train & test

    Uses stratify=y
    → keeps class balance (very important in medical data)

    Saves processed CSVs

    Prints shapes for sanity check
    """
    target_column = "target"

    X = df.drop(columns=[target_column])
    y = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"],
        stratify=y
    )

    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)

    project_root = Path(__file__).resolve().parents[1]

    train_path = project_root / config["data"]["processed_train_path"]
    test_path = project_root / config["data"]["processed_test_path"]

    train_path.parent.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print("✅ Data preprocessing & split completed")
    print(f"Train shape: {train_df.shape}")
    print(f"Test shape: {test_df.shape}")


def main():
    config = load_config()
    project_root = Path(__file__).resolve().parents[1]
    raw_data_path = project_root / config["data"]["raw_path"]

    df=load_raw_data(raw_data_path)
    validate_data(df)

    preprocess_and_split(df, config)

if __name__ == "__main__":
    main()