"""
save_scaler.py
──────────────
Recrée le MinMaxScaler depuis le CSV original (identique au notebook).
Lance ce script UNE SEULE FOIS pour générer scaler.pkl et last_window.pkl.

Usage:
    python save_scaler.py
"""

import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# ── Mets le chemin vers ton fichier CSV ──────────────────────────────────────
CSV_PATH = "./data/lstm_sales_morocco.csv"   # adapte ce chemin si nécessaire

# ─────────────────────────────────────────────────────────────────────────────
print("Chargement du CSV...")
df = pd.read_csv(CSV_PATH, parse_dates=["Order Date"])

print(f"✅ {len(df)} lignes chargées")

# ── Reproduit exactement le notebook ─────────────────────────────────────────
# Cell 14: df.set_index('Order Date', inplace=True)
#           monthly_sales = df['Sales'].resample('ME').sum()
df.set_index("Order Date", inplace=True)
monthly_sales = df["Sales"].resample("ME").sum()

print(f"✅ {len(monthly_sales)} points mensuels")
print(f"   Premier mois : {monthly_sales.index[0].strftime('%Y-%m')}")
print(f"   Dernier mois : {monthly_sales.index[-1].strftime('%Y-%m')}")
print(f"   Min  : ${monthly_sales.min():.2f}")
print(f"   Max  : ${monthly_sales.max():.2f}")

# ── Cell 17: sales_scaled = MinMaxScaler() ───────────────────────────────────
#             monthly_sales_scaled = sales_scaled.fit_transform(...)
sales_scaled = MinMaxScaler()
monthly_sales_scaled = sales_scaled.fit_transform(monthly_sales.values.reshape(-1, 1))

# ── Sauvegarde du scaler ──────────────────────────────────────────────────────
with open("scaler.pkl", "wb") as f:
    pickle.dump(sales_scaled, f)
print("\n✅ scaler.pkl sauvegardé")

# ── Sauvegarde de la dernière fenêtre de 12 mois (window=12 comme notebook) ──
last_window = monthly_sales_scaled[-12:]
with open("last_window.pkl", "wb") as f:
    pickle.dump(last_window, f)
print("✅ last_window.pkl sauvegardé")
print(f"   Dernier mois : {monthly_sales.index[-1].strftime('%Y-%m')}")
print(f"   Ventes       : ${monthly_sales.iloc[-1]:.2f}")
print("\n🚀 Terminé — place scaler.pkl et last_window.pkl à côté de sales_predictor.keras")
