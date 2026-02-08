# kalman0.py, B. Harmon 1/1/2026
# inspired by Medium article

import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from pykalman import KalmanFilter

data = yf.download(
    "HPQ",
    start="2024-01-01",
    end="2025-01-01",
    auto_adjust=False,
    progress=False,
    threads=False,
)
prices = data["Close"]

kf = KalmanFilter(
    transition_matrices=[1],
    observation_matrices=[1],
    initial_state_mean=prices.iloc[0],
    initial_state_covariance=1,
    observation_covariance=1,
    transition_covariance=0.01
)

state_means, _ = kf.filter(prices.values)
kalman_series = pd.Series(state_means.flatten(), index=prices.index)

ma30 = prices.rolling(30).mean()

plt.figure(figsize=(12, 6))
plt.plot(prices, label="Price", alpha=0.5)
plt.plot(kalman_series, label="Kalman Filter")
plt.plot(ma30, label="30-Day Moving Average")
plt.legend()
plt.show()

