# House Price Prediction System

An end-to-end machine-learning project that estimates house prices from property features using Linear Regression and a Streamlit interface.

## Features
- Loads housing data from CSV using Pandas
- Removes duplicate records and fills missing numeric values with medians
- Uses property area, bedrooms, bathrooms, age, distance to city centre, and parking as features
- Splits data into training and testing sets
- Trains a Scikit-learn Linear Regression model
- Evaluates the model with MAE, RMSE, and R-squared
- Saves the trained model with Joblib
- Loads the saved model in a Streamlit app for interactive predictions

## Tools
Python, Pandas, NumPy, Scikit-learn, Joblib, Streamlit

## Project structure
```text
house_price_prediction_system/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── housing.csv
├── models/
│   └── house_price_model.joblib
└── outputs/
    ├── model_metrics.txt
    └── predictions.csv
```

## Run locally
1. Install Python 3.
2. Open this project folder in VS Code.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Train and save the model:
   ```bash
   python train_model.py
   ```
5. Launch the Streamlit application:
   ```bash
   streamlit run app.py
   ```

## Dataset note
The included housing dataset is synthetic illustrative data generated for demonstrating the complete workflow. It is not real estate market data and the predictions must not be used for actual property valuation. Replace it with a reliable, appropriately licensed local housing dataset for meaningful real-world use.

## Evaluation
The training script reports:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

## Author
G. Varsha
