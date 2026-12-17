"""Creates sample_data.csv with 24 months of made-up transactions."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
items = {("income", "Product Sales"): (52000, 2), ("income", "Services"): (23000, 2),
         ("expense", "Salaries"): (30000, 1), ("expense", "Rent"): (8000, 1),
         ("expense", "Marketing"): (3000, 3), ("expense", "Utilities"): (1200, 2),
         ("expense", "Software"): (900, 3)}
rows = []
for i, month in enumerate(pd.date_range("2024-12-01", periods=24, freq="MS")):
    for (kind, category), (base, count) in items.items():
        growth = 1 + i * (0.012 if kind == "income" else 0.006)
        for _ in range(count):
            day = month + pd.Timedelta(days=int(rng.integers(0, 28)))
            rows.append([day.date(), category, kind,
                         round(base * growth * rng.normal(1, 0.08) / count, 2)])
df = pd.DataFrame(rows, columns=["date", "category", "type", "amount"])
for idx in rng.choice(df[df["type"] == "expense"].index, 5, replace=False):
    df.loc[idx, "amount"] *= 4  # planted anomalies
df.sort_values("date").to_csv("sample_data.csv", index=False)
