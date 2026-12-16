# Real Estate Price Predictor

Real Estate Price Prediction using Python and Machine Learning.

A simple Linear Regression model (scikit-learn) that predicts house price (Rs. lakh) from area (sq ft) and number of rooms.

- Dataset: 500 synthetic houses generated with NumPy (seed 42)
- Split: 80% train, 10% validation, 10% test
- Test result: R² = 0.971, MAE = 6.27 lakh, RMSE = 8.43 lakh

## Run

    pip install -r requirements.txt
    python real_estate_price_predictor.py

The program prints the metrics and saves the dataset, `results.json` and four graphs in the same folder.

## Files

- `real_estate_price_predictor.py` : main program
- `housing_data.csv` : generated dataset
- `results.json`, `run_output.txt` : saved results of one run
- `fig_*.png` : graphs
- `requirements.txt` : libraries needed

Brainware University, B.Tech CSE (AI) project.
