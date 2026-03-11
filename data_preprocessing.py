"""
Data preprocessing module for Car Price Prediction project.
Handles cleaning, feature engineering, and train/test split.
"""

import warnings
warnings.filterwarnings('ignore')

import os
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

def _resolve_dataset_path(data_path: str) -> Path:
    base_dir = Path(__file__).resolve().parent
    p = Path(data_path)
    if not p.is_absolute():
        p = (base_dir / p).resolve()

    if not p.exists():
        raise FileNotFoundError(
            f"\n{'='*60}\n  DATA FILE NOT FOUND\n{'='*60}\n"
            f"Expected file: {str(p)}\n\n"
            f"Please download the 'Vehicle Dataset from CarDekho' from Kaggle:\n"
            f"https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho\n\n"
            f"Place a CSV file in the 'data/' folder (recommended name: 'car_data.csv'),\n"
            f"or pass the correct path into preprocess_data(data_path=...).\n"
            f"{'='*60}"
        )

    if p.is_dir():
        candidates = sorted(p.glob("*.csv"))
        if not candidates:
            raise IsADirectoryError(
                f"\n{'='*60}\n  DATA PATH IS A FOLDER\n{'='*60}\n"
                f"Path points to a folder: {str(p)}\n"
                f"But no .csv files were found inside it.\n"
                f"Fix: Move/rename the actual CSV into 'data/car_data.csv' (a file),\n"
                f"or pass the CSV path directly.\n"
                f"{'='*60}"
            )

        required_cols = {
            "name",
            "year",
            "selling_price",
            "km_driven",
            "fuel",
            "seller_type",
            "transmission",
            "owner",
            "mileage",
            "engine",
            "max_power",
            "seats",
        }

        # Prefer the CSV that best matches the expected schema (read header only).
        best_path: Path | None = None
        best_score = -1
        for c in candidates:
            try:
                cols = set(pd.read_csv(c, nrows=0).columns.str.strip())
            except Exception:
                continue
            score = len(required_cols & cols)
            if score > best_score:
                best_score = score
                best_path = c

        if best_path is not None and best_score >= 8:
            return best_path

        # Fallback to common names if schema probing didn't help.
        preferred_names = [
            "car_data.csv",
            "Car details v3.csv",
            "car details v4.csv",
            "CAR DETAILS FROM CAR DEKHO.csv",
            "car data.csv",
        ]
        for name in preferred_names:
            match = p / name
            if match.exists() and match.is_file():
                return match

        return candidates[0]

    return p


def load_data(data_path: str = "data/car_data.csv") -> pd.DataFrame:
    """
    Load the car dataset from CSV file.
    
    Args:
        data_path: Path to the CSV file.
        
    Returns:
        Loaded DataFrame.
    """
    dataset_path = _resolve_dataset_path(data_path)
    try:
        return pd.read_csv(dataset_path)
    except PermissionError as e:
        raise PermissionError(
            f"\n{'='*60}\n  PERMISSION ERROR READING DATASET\n{'='*60}\n"
            f"Tried to read: {str(dataset_path)}\n\n"
            f"Common causes on Windows:\n"
            f"- The CSV is open in Excel (file lock)\n"
            f"- The path points to a folder instead of a file\n\n"
            f"Fix: Close any program using the CSV, and ensure it's a real .csv file.\n"
            f"{'='*60}"
        ) from e


def extract_numeric_mileage(val) -> float:
    """
    Extract numeric value from mileage column (remove kmpl, km/kg).
    
    Args:
        val: Value from mileage column.
        
    Returns:
        Float value or np.nan.
    """
    if pd.isna(val):
        return np.nan
    val_str = str(val).strip()
    val_str = re.sub(r'kmpl|km/kg', '', val_str, flags=re.I).strip()
    try:
        return float(val_str)
    except ValueError:
        return np.nan


def extract_numeric_engine(val) -> float:
    """
    Extract numeric value from engine column (remove CC).
    
    Args:
        val: Value from engine column.
        
    Returns:
        Float value or np.nan.
    """
    if pd.isna(val):
        return np.nan
    val_str = str(val).strip()
    val_str = re.sub(r'CC', '', val_str, flags=re.I).strip()
    try:
        return float(val_str)
    except ValueError:
        return np.nan


def extract_numeric_max_power(val) -> float:
    """
    Extract numeric value from max_power column (remove bhp, handle empty).
    
    Args:
        val: Value from max_power column.
        
    Returns:
        Float value or np.nan.
    """
    if pd.isna(val):
        return np.nan
    val_str = str(val).strip()
    val_str = re.sub(r'bhp', '', val_str, flags=re.I).strip()
    if val_str == '' or val_str.lower() == 'null':
        return np.nan
    try:
        return float(val_str)
    except ValueError:
        return np.nan


def preprocess_data(data_path: str = "data/car_data.csv", 
                    test_size: float = 0.2,
                    random_state: int = 42):
    """
    Complete preprocessing pipeline: cleaning, feature engineering, scaling.
    
    Args:
        data_path: Path to the CSV file.
        test_size: Fraction for test set.
        random_state: Random seed for reproducibility.
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test, scaler, feature_names).
    """
    print("="*60 + "\n  DATA PREPROCESSING\n" + "="*60)
    
    df = load_data(data_path)
    print(f"\nInitial shape: {df.shape}")
    print(f"Initial dtypes:\n{df.dtypes}")
    
    # CLEANING
    print("\n--- Cleaning Numeric Columns ---")
    
    df['mileage'] = df['mileage'].apply(extract_numeric_mileage)
    df['engine'] = df['engine'].apply(extract_numeric_engine)
    df['max_power'] = df['max_power'].apply(extract_numeric_max_power)
    
    # Fill numeric nulls with median
    numeric_cols = ['mileage', 'engine', 'max_power', 'seats']
    for col in numeric_cols:
        if col in df.columns:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
    
    # Fill categorical nulls with mode
    cat_cols = ['fuel', 'seller_type', 'transmission', 'owner']
    for col in cat_cols:
        if col in df.columns:
            mode_val = df[col].mode()[0] if not df[col].mode().empty else 'Unknown'
            df[col].fillna(mode_val, inplace=True)
    
    print(f"Shape after null filling: {df.shape}")
    
    # Outlier removal using IQR
    print("\n--- Outlier Removal (IQR) ---")
    initial_rows = len(df)
    
    Q1_price = df['selling_price'].quantile(0.25)
    Q3_price = df['selling_price'].quantile(0.75)
    IQR_price = Q3_price - Q1_price
    lower_price = Q1_price - 1.5 * IQR_price
    upper_price = Q3_price + 1.5 * IQR_price
    
    Q1_km = df['km_driven'].quantile(0.25)
    Q3_km = df['km_driven'].quantile(0.75)
    IQR_km = Q3_km - Q1_km
    lower_km = Q1_km - 1.5 * IQR_km
    upper_km = Q3_km + 1.5 * IQR_km
    
    df = df[
        (df['selling_price'] >= lower_price) & (df['selling_price'] <= upper_price) &
        (df['km_driven'] >= lower_km) & (df['km_driven'] <= upper_km)
    ]
    
    rows_removed = initial_rows - len(df)
    print(f"Rows removed as outliers: {rows_removed}")
    print(f"Shape after outlier removal: {df.shape}")
    
    # FEATURE ENGINEERING
    print("\n--- Feature Engineering ---")
    
    df['car_age'] = 2024 - df['year']
    df['brand'] = df['name'].astype(str).str.split().str[0].str.lower().str.strip()
    
    # Keep top 15 brands, replace rest with 'other'
    top_15_brands = df['brand'].value_counts().head(15).index.tolist()
    df['brand'] = df['brand'].apply(lambda x: x if x in top_15_brands else 'other')
    
    df['price_per_km'] = df['selling_price'] / (df['km_driven'] + 1)
    
    print(f"Shape after feature engineering: {df.shape}")
    
    # Label encoding
    label_encoders = {}
    for col in ['fuel', 'seller_type', 'transmission', 'owner']:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
    
    # One-hot encode brand
    brand_dummies = pd.get_dummies(df['brand'], prefix='brand', drop_first=False)
    df = pd.concat([df.drop('brand', axis=1), brand_dummies], axis=1)
    
    print(f"Shape after encoding: {df.shape}")
    print(f"Dtypes after encoding:\n{df.dtypes}")
    
    # Log transform target and km_driven
    y = np.log1p(df['selling_price'])
    df = df.drop('selling_price', axis=1)
    df['km_driven'] = np.log1p(df['km_driven'])
    
    # Features for model (exclude name, year, price_per_km - price_per_km leaks target)
    # Also drop `torque` (free-form text like "190Nm@ 2000rpm") unless explicitly parsed.
    exclude_cols = ['name', 'year', 'price_per_km', 'torque']
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    X = df[feature_cols]
    
    # StandardScaler on all numeric features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X = pd.DataFrame(X_scaled, columns=feature_cols, index=X.index)
    
    print(f"\nFinal feature shape: {X.shape}")
    print(f"Feature names: {feature_cols}")
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    print(f"\nX_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"X_test: {X_test.shape}, y_test: {y_test.shape}")
    
    return X_train, X_test, y_train, y_test, scaler, feature_cols, label_encoders, top_15_brands


if __name__ == "__main__":
    preprocess_data()
