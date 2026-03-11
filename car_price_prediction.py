"""
Master runner script for Car Price Prediction project.
Orchestrates EDA, preprocessing, model training, and sample predictions.
"""

import warnings
warnings.filterwarnings('ignore')

from eda_analysis import run_eda
from data_preprocessing import preprocess_data
from model_evaluation import run_model_evaluation
from predict import run_demo_predictions


def main():
    """
    Run the complete ML pipeline: EDA, preprocessing, training, predictions.
    """
    # Step 1: Exploratory Data Analysis
    run_eda()
    
    # Step 2: Data Preprocessing
    X_train, X_test, y_train, y_test, scaler, feature_names, label_encoders, top_15_brands = preprocess_data()
    
    # Step 3: Model Training & Evaluation
    run_model_evaluation(
        X_train, X_test, y_train, y_test,
        scaler, feature_names, label_encoders, top_15_brands
    )
    
    # Step 4: Sample Predictions
    run_demo_predictions()
    
    print("\n" + "="*60)
    print("  Pipeline complete! Check outputs/ folder.")
    print("="*60)


if __name__ == "__main__":
    main()
