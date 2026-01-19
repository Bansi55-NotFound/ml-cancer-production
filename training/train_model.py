import pandas as pd
import  yaml
from pathlib import Path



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

def main():
    config = load_config()
    project_root = Path(__file__).resolve().parents[1]
    raw_data_path = project_root / config["data"]["raw_path"]

    df=load_raw_data(raw_data_path)
    validate_data(df)

if __name__ == "__main__":
    main()