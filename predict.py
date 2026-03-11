"""
Prediction interface for Car Price Prediction project.
Loads the trained model and predicts car prices from input features.
"""

import warnings
warnings.filterwarnings('ignore')

import os
import re
import numpy as np
import pandas as pd
import joblib


def load_model(model_path: str = "outputs/models/best_car_price_model.pkl"):
    """
    Load the trained model bundle from disk.
    
    Args:
        model_path: Path to the saved model file.
        
    Returns:
        Model bundle dict with model, scaler, encoders, etc.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run car_price_prediction.py first to train the model."
        )
    return joblib.load(model_path)


def extract_numeric_mileage(val) -> float:
    """Extract numeric from mileage (kmpl, km/kg)."""
    if pd.isna(val):
        return 0.0
    val_str = str(val).strip()
    val_str = re.sub(r'kmpl|km/kg', '', val_str, flags=re.I).strip()
    try:
        return float(val_str)
    except ValueError:
        return 0.0


def extract_numeric_engine(val) -> float:
    """Extract numeric from engine (CC)."""
    if pd.isna(val):
        return 0.0
    val_str = str(val).strip()
    val_str = re.sub(r'CC', '', val_str, flags=re.I).strip()
    try:
        return float(val_str)
    except ValueError:
        return 0.0


def extract_numeric_max_power(val) -> float:
    """Extract numeric from max_power (bhp)."""
    if pd.isna(val):
        return 0.0
    val_str = str(val).strip()
    val_str = re.sub(r'bhp', '', val_str, flags=re.I).strip()
    if val_str == '' or val_str.lower() == 'null':
        return 0.0
    try:
        return float(val_str)
    except ValueError:
        return 0.0


def preprocess_input(input_dict: dict, bundle: dict) -> np.ndarray:
    """
    Apply same preprocessing as training to a single input.
    
    Args:
        input_dict: Dict with keys brand, year, km_driven, fuel, seller_type,
                    transmission, owner, mileage, engine, max_power, seats.
        bundle: Model bundle with scaler, label_encoders, top_15_brands, feature_names.
        
    Returns:
        Preprocessed feature array ready for prediction.
    """
    scaler = bundle['scaler']
    label_encoders = bundle['label_encoders']
    top_15_brands = bundle['top_15_brands']
    feature_names = bundle['feature_names']
    
    # Extract and clean
    year = int(input_dict.get('year', 2020))
    km_driven = float(input_dict.get('km_driven', 0))
    mileage = extract_numeric_mileage(input_dict.get('mileage', 0))
    engine = extract_numeric_engine(input_dict.get('engine', 0))
    max_power = extract_numeric_max_power(input_dict.get('max_power', 0))
    seats = float(input_dict.get('seats', 5))
    
    car_age = 2024 - year
    brand = str(input_dict.get('brand', 'other')).lower().strip().split()[0] if input_dict.get('brand') else 'other'
    if brand not in top_15_brands:
        brand = 'other'
    
    # Label encode (handle unseen labels)
    def safe_transform(encoder, val, default_idx=0):
        """Transform with fallback for unseen labels."""
        try:
            return encoder.transform([val])[0]
        except ValueError:
            return default_idx
    
    fuel = safe_transform(label_encoders['fuel'], str(input_dict.get('fuel', 'Petrol')))
    seller_type = safe_transform(label_encoders['seller_type'], str(input_dict.get('seller_type', 'Individual')))
    transmission = safe_transform(label_encoders['transmission'], str(input_dict.get('transmission', 'Manual')))
    owner = safe_transform(label_encoders['owner'], str(input_dict.get('owner', 'First Owner')))
    
    # Build feature row - match training order (price_per_km excluded - leaks target)
    row = {}
    for fn in feature_names:
        row[fn] = 0  # Initialize all
    row.update({
        'car_age': car_age,
        'km_driven': np.log1p(km_driven),
        'fuel': fuel,
        'seller_type': seller_type,
        'transmission': transmission,
        'owner': owner,
        'mileage': mileage,
        'engine': engine,
        'max_power': max_power,
        'seats': seats,
    })
    # One-hot brand
    brand_col = f'brand_{brand}'
    if brand_col in feature_names:
        row[brand_col] = 1
    
    # Build DataFrame with exact feature order
    X = pd.DataFrame([row])[feature_names]
    
    X_scaled = scaler.transform(X)
    return X_scaled


def predict_price(input_dict: dict, model_path: str = "outputs/models/best_car_price_model.pkl") -> str:
    """
    Predict car selling price from input features.
    
    Args:
        input_dict: Dict with brand, year, km_driven, fuel, seller_type,
                    transmission, owner, mileage, engine, max_power, seats.
        model_path: Path to saved model.
        
    Returns:
        Formatted price string e.g. "Predicted Selling Price: ₹12,45,000"
    """
    bundle = load_model(model_path)
    model = bundle['model']
    
    X = preprocess_input(input_dict, bundle)
    log_price = model.predict(X)[0]
    price_inr = np.expm1(log_price)
    
    # Format with Indian number system (Rs. for cross-platform console compatibility)
    formatted = f"Rs. {price_inr:,.0f}"
    return f"Predicted Selling Price: {formatted}"


def run_demo_predictions():
    """
    Run 3 sample predictions and print results.
    """
    print("="*60 + "\n  SAMPLE PREDICTIONS\n" + "="*60)
    
    samples = [
        {
            "brand": "Maruti Swift",
            "year": 2018,
            "km_driven": 45000,
            "fuel": "Petrol",
            "seller_type": "Individual",
            "transmission": "Manual",
            "owner": "First Owner",
            "mileage": 22.0,
            "engine": 1197,
            "max_power": 82.0,
            "seats": 5,
        },
        {
            "brand": "Honda City",
            "year": 2015,
            "km_driven": 80000,
            "fuel": "Diesel",
            "seller_type": "Dealer",
            "transmission": "Manual",
            "owner": "Second Owner",
            "mileage": 25.0,
            "engine": 1498,
            "max_power": 100.0,
            "seats": 5,
        },
        {
            "brand": "Toyota Fortuner",
            "year": 2020,
            "km_driven": 30000,
            "fuel": "Diesel",
            "seller_type": "Individual",
            "transmission": "Automatic",
            "owner": "First Owner",
            "mileage": 10.0,
            "engine": 2755,
            "max_power": 201.0,
            "seats": 7,
        },
    ]
    
    for i, sample in enumerate(samples, 1):
        print(f"\nSample {i}: {sample['brand']}, {sample['year']}, {sample['km_driven']} km")
        try:
            result = predict_price(sample)
            print(result)
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    run_demo_predictions()
