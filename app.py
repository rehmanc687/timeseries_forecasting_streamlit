import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error, mean_absolute_error

st.title("Temperature Forecasting App")

# Upload dataset
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    # Convert date
    df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y")
    df = df.sort_values("date")

    # Monthly anomaly calculation
    df["month"] = df["date"].dt.month
    monthly_mean = df.groupby("month")["temp"].mean()
    df["anomaly"] = df.apply(
        lambda x: x["temp"] - monthly_mean[x["month"]],
        axis=1
    )

    ts = df.set_index("date")["anomaly"].asfreq("D")

    st.subheader("Time Series Preview")
    st.line_chart(ts)

    # Train-test split
    split_index = int(len(ts) * 0.85)
    train_ts = ts.iloc[:split_index]
    test_ts = ts.iloc[split_index:]

    # Holt Winters model
    hw_model = ExponentialSmoothing(
        train_ts,
        trend="add",
        seasonal="add",
        seasonal_periods=365
    ).fit()

    hw_forecast = hw_model.forecast(len(test_ts))

    # Plot Holt-Winters
    fig1, ax1 = plt.subplots()
    ax1.plot(train_ts, label="Train")
    ax1.plot(test_ts, label="Test")
    ax1.plot(hw_forecast, label="HW Forecast")
    ax1.legend()
    st.pyplot(fig1)

    rmse_hw = np.sqrt(mean_squared_error(test_ts, hw_forecast))
    st.write("HW RMSE:", rmse_hw)

    # ARIMA model
    arima_model = ARIMA(train_ts, order=(5,1,5))
    arima_res = arima_model.fit()

    arima_fc = arima_res.get_forecast(steps=len(test_ts))
    mean_fc = arima_fc.predicted_mean

    fig2, ax2 = plt.subplots()
    ax2.plot(train_ts, label="Train")
    ax2.plot(test_ts, label="Test")
    ax2.plot(mean_fc, label="ARIMA Forecast")
    ax2.legend()
    st.pyplot(fig2)

    rmse_arima = np.sqrt(mean_squared_error(test_ts, mean_fc))
    st.write("ARIMA RMSE:", rmse_arima)

    st.success("Forecast completed successfully!")
