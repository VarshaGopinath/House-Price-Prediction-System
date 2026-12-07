"""Train and evaluate a Linear Regression house-price model."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "housing.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

FEATURES = [
    "Area_sqft", "Bedrooms", "Bathrooms",
    "Age_years", "Distance_to_city_km", "Parking"
]
TARGET = "Price_INR"

def load_and_clean_data():
    """Load the housing dataset and handle missing/duplicate values."""
    if not DATA_PATH.exists():
        raise FileNotFoundError("Place housing.csv inside the data folder.")
    data = pd.read_csv(DATA_PATH)
    data = data.drop_duplicates()
    for column in FEATURES + [TARGET]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
        data[column] = data[column].fillna(data[column].median())
    return data

def train_model(data):
    """Split data, train Linear Regression, evaluate and save the model."""
    X = data[FEATURES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES}, MODEL_DIR / "house_price_model.joblib")

    metrics = (
        f"Model: Linear Regression\n"
        f"Rows used: {len(data)}\n"
        f"Mean Absolute Error (MAE): Rs. {mae:,.2f}\n"
        f"Root Mean Squared Error (RMSE): Rs. {rmse:,.2f}\n"
        f"R-squared (R2): {r2:.4f}\n"
    )
    (OUTPUT_DIR / "model_metrics.txt").write_text(metrics, encoding="utf-8")
    pd.DataFrame({"Actual_Price": y_test, "Predicted_Price": predictions}).to_csv(
        OUTPUT_DIR / "predictions.csv", index=False
    )
    print(metrics)
    print(f"Saved trained model to: {MODEL_DIR / 'house_price_model.joblib'}")
    return model

def main():
    data = load_and_clean_data()
    print(f"Loaded and cleaned {len(data)} housing records.")
    print("\nDataset summary:")
    print(data[FEATURES + [TARGET]].describe().round(2))
    train_model(data)
    print("\nTraining and evaluation completed successfully.")

if __name__ == "__main__":
    main()
