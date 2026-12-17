"""Data cleaning, KPIs, forecasting, anomaly detection and insights."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression

REQUIRED = ["date", "category", "type", "amount"]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower()
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").abs()
    df["type"] = df["type"].astype(str).str.strip().str.lower()
    df["category"] = df["category"].astype(str).str.strip()
    df = df.dropna(subset=["date", "amount"])
    df = df[df["type"].isin(["income", "expense"])]
    if df.empty:
        raise ValueError("No valid rows. 'type' must be income or expense.")
    return df.sort_values("date").reset_index(drop=True)


def monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    m = df.pivot_table(index=df["date"].dt.to_period("M"), columns="type",
                       values="amount", aggfunc="sum", fill_value=0)
    m = m.reindex(columns=["income", "expense"], fill_value=0)
    full = pd.period_range(m.index.min(), m.index.max(), freq="M")
    m = m.reindex(full, fill_value=0)
    m["profit"] = m["income"] - m["expense"]
    m.index = m.index.to_timestamp()
    m.index.name = "month"
    return m


def forecast(monthly: pd.DataFrame, periods: int = 3) -> pd.DataFrame:
    """Linear trend forecast. Needs at least 3 months of data."""
    if len(monthly) < 3:
        return pd.DataFrame()
    x = np.arange(len(monthly)).reshape(-1, 1)
    future = np.arange(len(monthly), len(monthly) + periods).reshape(-1, 1)
    out = {}
    for col in ["income", "expense"]:
        model = LinearRegression().fit(x, monthly[col])
        out[col] = model.predict(future).clip(min=0)
    dates = pd.date_range(monthly.index[-1], periods=periods + 1, freq="MS")[1:]
    result = pd.DataFrame(out, index=pd.Index(dates, name="month"))
    result["profit"] = result["income"] - result["expense"]
    return result


def detect_anomalies(df: pd.DataFrame, contamination: float = 0.02) -> pd.DataFrame:
    """Isolation Forest on each amount relative to its category's median."""
    if len(df) < 20:
        return df.iloc[0:0]
    median = df.groupby(["type", "category"])["amount"].transform("median")
    ratio = df["amount"] / median.replace(0, 1)
    features = np.log1p(ratio).to_frame()
    model = IsolationForest(contamination=contamination, random_state=42)
    flags = model.fit_predict(features)
    out = df.assign(times_typical=ratio.round(1))
    return out[(flags == -1) & (ratio > 1)].sort_values("times_typical", ascending=False)


def insights(df, monthly, predicted, anomalies) -> list[str]:
    income, expense = monthly["income"].sum(), monthly["expense"].sum()
    notes = []
    if income:
        margin = (income - expense) / income * 100
        notes.append(f"Profit margin for the period is {margin:.1f}%.")
    spend = df[df["type"] == "expense"].groupby("category")["amount"].sum()
    if not spend.empty:
        share = spend.max() / spend.sum() * 100
        notes.append(f"{spend.idxmax()} is the largest expense ({share:.0f}% of spending).")
    if len(monthly) >= 2 and monthly["expense"].iloc[-2]:
        change = (monthly["expense"].iloc[-1] / monthly["expense"].iloc[-2] - 1) * 100
        word = "rose" if change >= 0 else "fell"
        notes.append(f"Expenses {word} {abs(change):.1f}% in the latest month.")
    if not predicted.empty:
        notes.append(f"Forecast profit for the next {len(predicted)} months: "
                     f"{predicted['profit'].sum():,.0f}.")
    if len(anomalies):
        notes.append(f"{len(anomalies)} unusual transactions need review.")
    return notes
