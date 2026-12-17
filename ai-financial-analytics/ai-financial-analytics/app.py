"""Run with: streamlit run app.py"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import analytics as an

st.set_page_config(page_title="Financial Data Analytics", layout="wide")
st.title("AI-Powered Financial Data Analytics")

with st.sidebar:
    upload = st.file_uploader("Upload transactions (CSV)", type="csv")
    st.caption("Columns: date, category, type (income/expense), amount")
    months = st.slider("Months to forecast", 1, 12, 3)
    sensitivity = st.slider("Anomaly sensitivity (%)", 1, 10, 2)

try:
    source = upload or Path(__file__).parent / "sample_data.csv"
    df = an.clean(pd.read_csv(source))
except Exception as error:
    st.error(f"Could not read the file. {error}")
    st.stop()

if upload is None:
    st.info("Showing sample data. Upload your own CSV from the sidebar.")

monthly = an.monthly_summary(df)
predicted = an.forecast(monthly, months)
anomalies = an.detect_anomalies(df, sensitivity / 100)

a, b, c = st.columns(3)
a.metric("Total income", f"{monthly['income'].sum():,.0f}")
b.metric("Total expenses", f"{monthly['expense'].sum():,.0f}")
c.metric("Net profit", f"{monthly['profit'].sum():,.0f}")

st.subheader("Key insights")
for note in an.insights(df, monthly, predicted, anomalies):
    st.markdown(f"- {note}")

overview, forecast_tab, anomaly_tab, data_tab = st.tabs(
    ["Overview", "Forecast", "Anomalies", "Data"])

with overview:
    st.plotly_chart(px.line(monthly.reset_index(), x="month",
                            y=["income", "expense", "profit"], markers=True,
                            title="Monthly performance"))
    spend = df[df["type"] == "expense"].groupby("category", as_index=False)["amount"].sum()
    st.plotly_chart(px.bar(spend.sort_values("amount"), x="amount", y="category",
                           orientation="h", title="Expenses by category"))

with forecast_tab:
    if predicted.empty:
        st.warning("Add at least 3 months of data to see a forecast.")
    else:
        both = pd.concat([monthly.assign(kind="actual"),
                          predicted.assign(kind="forecast")])
        st.plotly_chart(px.line(both.reset_index(), x="month", y="profit",
                                color="kind", markers=True, title="Profit forecast"))
        st.dataframe(predicted.round(0))
        st.caption("A straight-line trend estimate, not financial advice.")

with anomaly_tab:
    if anomalies.empty:
        st.write("No unusual transactions found (at least 20 rows are needed).")
    else:
        st.write("Amounts far above what is typical for their category:")
        st.dataframe(anomalies, hide_index=True)

with data_tab:
    st.dataframe(df, hide_index=True)
    st.download_button("Download cleaned data", df.to_csv(index=False),
                       "cleaned_data.csv", "text/csv")
