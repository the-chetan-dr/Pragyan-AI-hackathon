# CodeAlpha Car Price Prediction
<img width="1863" height="843" alt="Screenshot 2026-03-11 164221" src="https://github.com/user-attachments/assets/c7a3921c-1fa0-444e-a7d1-5cd520b1fc06" />

<img width="1859" height="847" alt="Screenshot 2026-03-11 164310" src="https://github.com/user-attachments/assets/68c56af2-fdac-44a0-8d13-804ee8bc1598" />
<img width="1899" height="762" alt="Screenshot 2026-03-11 164321" src="https://github.com/user-attachments/assets/02f9b1ba-9bfe-42ba-94e0-75f6b82a4390" />



<img width="1832" height="808" alt="Screenshot 2026-03-11 164330" src="https://github.com/user-attachments/assets/f74fd41d-34c7-4940-ba40-304d9a3edfa9" />
<img width="1903" height="737" alt="Screenshot 2026-03-11 164339" src="https://github.com/user-attachments/assets/0505a2d5-7cd8-4484-a391-f65e448224b0" />
<img width="1875" height="812" alt="Screenshot 2026-03-11 164348" src="https://github.com/user-attachments/assets/10317c82-0c0d-4d31-8bfa-de0f45e71d30" />
<img width="1866" height="693" alt="Screenshot 2026-03-11 164358" src="https://github.com/user-attachments/assets/c91493cf-8860-4f81-abf0-bb33a38e297f" />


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

