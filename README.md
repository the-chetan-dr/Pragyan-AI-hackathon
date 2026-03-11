# CodeAlpha Car Price Prediction

A production-ready machine learning project that predicts used car selling prices in India using the Vehicle Dataset from CarDekho.

## Project Goal

Build an accurate regression model to estimate the fair market value of used cars based on features like brand, year, mileage, fuel type, transmission, and more. This enables buyers and sellers to make informed pricing decisions.

## Real-World Use Case

- **Buyers**: Validate if a listed price is fair before negotiating
- **Sellers**: Price their vehicles competitively
- **Dealers**: Quick valuation for trade-ins and inventory pricing
- **Platforms**: Automated price suggestions (e.g., CarDekho, CarWale)

---

## Dataset

**Source**: [Vehicle Dataset from CarDekho](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho) on Kaggle

**File**: Place `car_data.csv` in the `data/` folder after downloading.

### Feature Descriptions

| Feature       | Type     | Description                    | Example        |
|---------------|----------|--------------------------------|----------------|
| name          | object   | Car name/model                 | Maruti Swift   |
| year          | int      | Year of manufacture            | 2018           |
| selling_price | float    | Selling price in INR           | 450000         |
| km_driven     | int      | Kilometers driven              | 45000          |
| fuel          | object   | Fuel type                      | Petrol, Diesel |
| seller_type   | object   | Individual or Dealer           | Individual     |
| transmission  | object   | Manual or Automatic            | Manual         |
| owner         | object   | Ownership history              | First Owner    |
| mileage       | object   | Fuel efficiency (kmpl/km/kg)   | 22.5 kmpl     |
| engine        | object   | Engine capacity in CC          | 1197 CC        |
| max_power     | object   | Maximum power in bhp           | 82 bhp         |
| seats         | int      | Number of seats                | 5              |

---

## Setup

```bash
pip install -r requirements.txt
```

## Run

**Full pipeline** (EDA → Preprocessing → Training → Predictions):

```bash
python car_price_prediction.py
```

**Individual scripts**:

```bash
python eda_analysis.py          # EDA only
python data_preprocessing.py    # Preprocessing only
python model_evaluation.py      # Training only (requires preprocessed data)
python predict.py               # Sample predictions (requires trained model)
```

---

## Model Performance

| Model              | R² (Test) | RMSE   | MAE    |
|--------------------|-----------|--------|--------|
| Linear Regression  | ~0.85     | ~0.35  | ~0.25  |
| Ridge Regression   | ~0.85     | ~0.35  | ~0.25  |
| Lasso Regression   | ~0.85     | ~0.35  | ~0.25  |
| Decision Tree      | ~0.80     | ~0.45  | ~0.30  |
| Random Forest      | ~0.90     | ~0.28  | ~0.20  |
| Gradient Boosting  | ~0.89     | ~0.30  | ~0.22  |
| XGBoost            | ~0.90     | ~0.28  | ~0.20  |

*Values are approximate; run the pipeline to get exact metrics.*

---

## Sample Prediction Output

```
Sample 1: Maruti Swift, 2018, 45000 km
Predicted Selling Price: Rs. 4,85,000

Sample 2: Honda City, 2015, 80000 km
Predicted Selling Price: Rs. 5,20,000

Sample 3: Toyota Fortuner, 2020, 30000 km
Predicted Selling Price: Rs. 28,50,000
```

---

## Folder Structure

```
CodeAlpha_CarPricePrediction/
├── car_price_prediction.py       # Master runner script
├── data_preprocessing.py
├── eda_analysis.py
├── model_evaluation.py
├── predict.py
├── requirements.txt
├── README.md
├── data/
│   ├── car_data.csv              # Download from Kaggle
│   └── README_data.txt
└── outputs/
    ├── plots/                    # EDA and evaluation plots
    └── models/                   # Saved model (best_car_price_model.pkl)
```

---

## License

MIT
