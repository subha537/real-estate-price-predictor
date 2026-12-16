"""
Real Estate Price Predictor
---------------------------
Builds and evaluates a simple Linear Regression model (scikit-learn) that
predicts house prices from square footage and room count.

Run:  python real_estate_price_predictor.py
"""

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

RANDOM_STATE = 42
N_SAMPLES = 500


def generate_dataset(n=N_SAMPLES, seed=RANDOM_STATE):
    """Create a synthetic housing dataset (price in Rs. lakh)."""
    rng = np.random.default_rng(seed)
    sqft = rng.integers(500, 3501, n)
    # room count loosely follows size, so the two features are correlated
    rooms = np.clip(np.round(sqft / 700 + rng.normal(0, 0.8, n)), 1, 8).astype(int)
    noise = rng.normal(0, 8, n)  # Rs. lakh
    price = 5 + 0.045 * sqft + 4.5 * rooms + noise
    return pd.DataFrame({"sqft": sqft, "rooms": rooms, "price_lakh": price.round(2)})


def split_data(df):
    """80% train, 10% validation, 10% test."""
    X, y = df[["sqft", "rooms"]], df["price_lakh"]
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=RANDOM_STATE)
    return X_train, X_val, X_test, y_train, y_val, y_test


def evaluate(model, X, y):
    pred = model.predict(X)
    mse = mean_squared_error(y, pred)
    return {"MAE": mean_absolute_error(y, pred), "MSE": mse,
            "RMSE": float(np.sqrt(mse)), "R2": r2_score(y, pred)}


def main():
    df = generate_dataset()
    df.to_csv("housing_data.csv", index=False)
    print("Dataset shape:", df.shape)
    print(df.describe().round(2))

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    print(f"\nTrain/Val/Test sizes: {len(X_train)}/{len(X_val)}/{len(X_test)}")

    model = LinearRegression().fit(X_train, y_train)
    print("\nIntercept :", round(model.intercept_, 4))
    print("Coef sqft :", round(model.coef_[0], 5))
    print("Coef rooms:", round(model.coef_[1], 4))

    results = {name: evaluate(model, X, y) for name, X, y in
               [("train", X_train, y_train), ("validation", X_val, y_val),
                ("test", X_test, y_test)]}
    for name, m in results.items():
        print(f"\n{name.upper()} -> " + ", ".join(f"{k}={v:.4f}" for k, v in m.items()))

    # Sample predictions
    print("\nSample predictions:")
    for sqft, rooms in [(850, 2), (1200, 3), (1800, 4), (2500, 5)]:
        p = model.predict(pd.DataFrame({"sqft": [sqft], "rooms": [rooms]}))[0]
        print(f"  {sqft} sq ft, {rooms} rooms -> Rs. {p:.2f} lakh")

    # Save numbers for the report
    out = {"intercept": model.intercept_, "coef_sqft": model.coef_[0],
           "coef_rooms": model.coef_[1], "results": results,
           "sizes": [len(X_train), len(X_val), len(X_test)],
           "corr": df.corr().round(3).to_dict()}
    with open("results.json", "w") as f:
        json.dump(out, f, indent=2, default=float)

    # Plots
    pred_test = model.predict(X_test)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    sc = ax.scatter(df.sqft, df.price_lakh, c=df.rooms, cmap="viridis", s=14)
    plt.colorbar(sc, label="Rooms")
    ax.set(xlabel="Area (sq ft)", ylabel="Price (Rs. lakh)",
           title="Area vs Price (colour = room count)")
    fig.tight_layout(); fig.savefig("fig_scatter.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.scatter(y_test, pred_test, s=22, alpha=0.8)
    lo, hi = y_test.min(), y_test.max()
    ax.plot([lo, hi], [lo, hi], "r--", label="Perfect prediction")
    ax.set(xlabel="Actual price (Rs. lakh)", ylabel="Predicted price (Rs. lakh)",
           title="Actual vs Predicted (test set)")
    ax.legend(); fig.tight_layout(); fig.savefig("fig_actual_pred.png", dpi=200); plt.close(fig)

    resid = y_test - pred_test
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(pred_test, resid, s=22, alpha=0.8)
    ax.axhline(0, color="r", ls="--")
    ax.set(xlabel="Predicted price (Rs. lakh)", ylabel="Residual (Rs. lakh)",
           title="Residual plot (test set)")
    fig.tight_layout(); fig.savefig("fig_residual.png", dpi=200); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    axes[0].hist(df.price_lakh, bins=25, color="#4C72B0"); axes[0].set(title="Price distribution", xlabel="Price (Rs. lakh)")
    axes[1].hist(df.sqft, bins=25, color="#55A868"); axes[1].set(title="Area distribution", xlabel="Area (sq ft)")
    fig.tight_layout(); fig.savefig("fig_hist.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
