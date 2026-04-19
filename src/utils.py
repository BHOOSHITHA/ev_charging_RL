import numpy as np
import pandas as pd

def generate_tou_prices(hours=24):
    """
    Generates a synthetic Time-of-Use (TOU) price curve.
    Simulates high prices during peak hours (17:00-21:00) and low elsewhere.
    Ref: Optimization leverages TOU pricing to minimize costs.
    """
    prices = []
    for h in range(hours):
        # Peak hours: 5 PM to 9 PM (17-21)
        if 17 <= h <= 21:
            prices.append(0.30)  # $0.30 per kWh
        # Off-peak
        else:
            prices.append(0.10)  # $0.10 per kWh
    return np.array(prices)

def plot_training_results(rewards):
    """Helper to smooth and format training data."""
    series = pd.Series(rewards)
    smooth = series.rolling(window=50).mean()
    return smooth