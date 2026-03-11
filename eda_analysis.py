"""
Exploratory Data Analysis module for Car Price Prediction project.
Performs comprehensive EDA and generates visualization plots.
"""

import warnings
warnings.filterwarnings('ignore')

import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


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
            f"or pass the correct path into run_eda(data_path=...).\n"
            f"{'='*60}"
        )

    # Common mistake: `data/car_data.csv` is created as a folder containing CSVs.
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

        # Prefer the CSV that best matches expected schema (read header only).
        required_cols = {
            "name",
            "year",
            "selling_price",
            "km_driven",
            "fuel",
            "seller_type",
            "transmission",
            "owner",
        }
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

        if best_path is not None and best_score >= 6:
            return best_path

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
        
    Raises:
        FileNotFoundError: If the data file is not found.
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


def run_eda(data_path: str = "data/car_data.csv") -> pd.DataFrame:
    """
    Run complete exploratory data analysis on the car dataset.
    
    Args:
        data_path: Path to the CSV file.
        
    Returns:
        DataFrame after EDA (with car_age and brand if applicable).
    """
    output_dir = "outputs/plots"
    os.makedirs(output_dir, exist_ok=True)
    
    print("="*60 + "\n  EXPLORATORY DATA ANALYSIS\n" + "="*60)
    
    # Load data
    df = load_data(data_path)
    
    # Basic info
    print("\n--- Dataset Shape ---")
    print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    
    print("\n--- Columns ---")
    print(df.columns.tolist())
    
    print("\n--- Data Types ---")
    print(df.dtypes)
    
    print("\n--- First 5 Rows ---")
    print(df.head())
    
    print("\n--- Describe ---")
    print(df.describe())
    
    print("\n--- Info ---")
    df.info()
    
    # Null values
    print("\n--- Null Value Count ---")
    null_counts = df.isnull().sum()
    null_pct = (df.isnull().sum() / len(df) * 100).round(2)
    null_df = pd.DataFrame({
        'Null Count': null_counts,
        'Null %': null_pct
    })
    print(null_df[null_df['Null Count'] > 0])
    if null_df['Null Count'].sum() == 0:
        print("No null values found.")
    
    # Duplicates
    print("\n--- Duplicate Rows ---")
    dup_count = df.duplicated().sum()
    print(f"Duplicate row count: {dup_count}")
    
    # Unique values for categorical columns
    print("\n--- Unique Values (Categorical) ---")
    for col in ['fuel', 'seller_type', 'transmission', 'owner']:
        if col in df.columns:
            print(f"\n{col}: {df[col].unique().tolist()}")
    
    # Selling price stats
    print("\n--- Selling Price Statistics ---")
    price = df['selling_price']
    print(f"Mean: {price.mean():.2f}")
    print(f"Median: {price.median():.2f}")
    print(f"Skewness: {price.skew():.4f}")
    print(f"Kurtosis: {price.kurtosis():.4f}")
    
    # Create car_age and brand for plots (pre-processing for EDA)
    df_plot = df.copy()
    df_plot['car_age'] = 2024 - df_plot['year']
    df_plot['brand'] = df_plot['name'].astype(str).str.split().str[0].str.lower().str.strip()
    
    # Generate all plots
    _create_plots(df_plot, output_dir)
    
    return df


def _create_plots(df: pd.DataFrame, output_dir: str) -> None:
    """
    Create and save all EDA visualization plots.
    
    Args:
        df: DataFrame with car_age and brand columns.
        output_dir: Directory to save plots.
    """
    try:
        plt.style.use('seaborn-v0_8-whitegrid')
    except (OSError, ValueError):
        try:
            plt.style.use('seaborn-whitegrid')
        except (OSError, ValueError):
            pass  # Use default style
    
    # 1. histogram_price.png
    plt.figure(figsize=(10, 6))
    plt.hist(df['selling_price'], bins=50, edgecolor='black', alpha=0.7)
    plt.title('Distribution of Selling Price (Raw)', fontsize=14)
    plt.xlabel('Selling Price (INR)')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'histogram_price.png'), dpi=150)
    plt.close()
    
    # 2. histogram_price_log.png
    plt.figure(figsize=(10, 6))
    plt.hist(np.log1p(df['selling_price']), bins=50, edgecolor='black', alpha=0.7)
    plt.title('Distribution of Log(Selling Price)', fontsize=14)
    plt.xlabel('Log(Selling Price)')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'histogram_price_log.png'), dpi=150)
    plt.close()
    
    # 3. bar_fuel_vs_price.png
    fuel_price = df.groupby('fuel')['selling_price'].mean().sort_values(ascending=False)
    plt.figure(figsize=(8, 5))
    fuel_price.plot(kind='bar', color='steelblue', edgecolor='black')
    plt.title('Average Selling Price by Fuel Type', fontsize=14)
    plt.xlabel('Fuel Type')
    plt.ylabel('Average Selling Price (INR)')
    plt.xticks(rotation=45, ha='right')
    plt.legend().remove()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'bar_fuel_vs_price.png'), dpi=150)
    plt.close()
    
    # 4. bar_transmission_price.png
    trans_price = df.groupby('transmission')['selling_price'].mean()
    plt.figure(figsize=(6, 5))
    trans_price.plot(kind='bar', color='coral', edgecolor='black')
    plt.title('Average Selling Price by Transmission', fontsize=14)
    plt.xlabel('Transmission')
    plt.ylabel('Average Selling Price (INR)')
    plt.xticks(rotation=0)
    plt.legend().remove()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'bar_transmission_price.png'), dpi=150)
    plt.close()
    
    # 5. bar_top_brands.png
    top_brands = df['brand'].value_counts().head(15)
    plt.figure(figsize=(10, 6))
    top_brands.plot(kind='bar', color='seagreen', edgecolor='black')
    plt.title('Count of Cars by Brand (Top 15)', fontsize=14)
    plt.xlabel('Brand')
    plt.ylabel('Count')
    plt.xticks(rotation=45, ha='right')
    plt.legend().remove()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'bar_top_brands.png'), dpi=150)
    plt.close()
    
    # 6. scatter_km_price.png
    plt.figure(figsize=(10, 6))
    for fuel_type in df['fuel'].unique():
        subset = df[df['fuel'] == fuel_type]
        plt.scatter(subset['km_driven'], subset['selling_price'], 
                   label=fuel_type, alpha=0.5, s=20)
    plt.title('Kilometers Driven vs Selling Price (by Fuel Type)', fontsize=14)
    plt.xlabel('Kilometers Driven')
    plt.ylabel('Selling Price (INR)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'scatter_km_price.png'), dpi=150)
    plt.close()
    
    # 7. scatter_age_price.png
    plt.figure(figsize=(10, 6))
    plt.scatter(df['car_age'], df['selling_price'], alpha=0.5, s=20)
    plt.title('Car Age vs Selling Price', fontsize=14)
    plt.xlabel('Car Age (years)')
    plt.ylabel('Selling Price (INR)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'scatter_age_price.png'), dpi=150)
    plt.close()
    
    # 8. boxplot_seller_type.png
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x='seller_type', y='selling_price')
    plt.title('Selling Price by Seller Type', fontsize=14)
    plt.xlabel('Seller Type')
    plt.ylabel('Selling Price (INR)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'boxplot_seller_type.png'), dpi=150)
    plt.close()
    
    # 9. boxplot_owners.png
    plt.figure(figsize=(10, 5))
    sns.boxplot(data=df, x='owner', y='selling_price')
    plt.title('Selling Price by Number of Owners', fontsize=14)
    plt.xlabel('Owner')
    plt.ylabel('Selling Price (INR)')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'boxplot_owners.png'), dpi=150)
    plt.close()
    
    # 10. heatmap_correlation.png
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    corr_matrix = df[numeric_cols].corr()
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=0.5)
    plt.title('Correlation Matrix (Numeric Features)', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'heatmap_correlation.png'), dpi=150)
    plt.close()
    
    # 11. bar_brand_avg_price.png
    brand_avg_price = df.groupby('brand')['selling_price'].mean()
    top_15_brands = brand_avg_price.nlargest(15).sort_values()
    plt.figure(figsize=(10, 6))
    top_15_brands.plot(kind='barh', color='teal', edgecolor='black')
    plt.title('Average Price by Brand (Top 15, Sorted)', fontsize=14)
    plt.xlabel('Average Selling Price (INR)')
    plt.ylabel('Brand')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'bar_brand_avg_price.png'), dpi=150)
    plt.close()
    
    # 12. line_year_price.png
    year_price = df.groupby('year')['selling_price'].mean().sort_index()
    plt.figure(figsize=(10, 5))
    year_price.plot(kind='line', marker='o', markersize=4)
    plt.title('Average Price Trend by Manufacture Year', fontsize=14)
    plt.xlabel('Year')
    plt.ylabel('Average Selling Price (INR)')
    plt.legend().remove()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'line_year_price.png'), dpi=150)
    plt.close()
    
    print(f"\nAll 12 plots saved to {output_dir}/")


if __name__ == "__main__":
    run_eda()
