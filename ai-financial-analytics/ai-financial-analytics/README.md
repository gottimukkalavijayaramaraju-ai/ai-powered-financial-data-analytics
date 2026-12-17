# AI-Powered Financial Data Analytics

A simple dashboard that turns transaction data into summaries, forecasts and alerts.

## Features
- CSV upload and data cleaning
- Income, expense and profit KPIs and charts
- Forecasting with Linear Regression
- Anomaly detection with Isolation Forest (machine learning)
- Rule-based plain-language insights

## Run (Python 3.10+)
    pip install -r requirements.txt
    streamlit run app.py

The app opens at http://localhost:8501 using `sample_data.csv` (made-up data).
Run `python generate_data.py` to recreate it.

## CSV format
    date,category,type,amount
    2026-01-05,Rent,expense,8000

## Files
- `app.py`: dashboard
- `analytics.py`: cleaning, forecasting, anomaly detection, insights
- `generate_data.py`: sample data

## Limitations and future work
The forecast ignores seasonality. Possible additions: ARIMA or Prophet, a chat
assistant using an LLM, database storage and user login.
