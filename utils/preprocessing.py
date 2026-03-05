"""
preprocessing.py
----------------
Loads and cleans the UCI Online Retail II dataset,
reframes it as a B2B procurement invoice dataset.

Expected input : raw Excel (.xlsx) or CSV file from UCI / Kaggle
Output         : clean pandas DataFrame with standardised column names
"""

import pandas as pd
import numpy as np
from pathlib import Path


# ---------------------------------------------------------------------------
# Column renaming map  (retail → invoice-fraud domain)
# ---------------------------------------------------------------------------
COLUMN_MAP = {
    "Invoice":     "invoice_id",
    "StockCode":   "item_code",
    "Description": "item_description",
    "Quantity":    "quantity",
    "InvoiceDate": "invoice_date",
    "Price":       "unit_price",
    "Customer ID": "vendor_id",
    "Country":     "country",
}


def load_raw(filepath: str | Path) -> pd.DataFrame:
    """
    Load the raw Online Retail II file.
    Supports .xlsx and .csv formats.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {filepath}\n"
            "Download from: https://archive.ics.uci.edu/dataset/502/online+retail+ii\n"
            "or            https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci"
        )

    print(f"[preprocessing] Loading file: {filepath.name} ...")
    if filepath.suffix == ".xlsx":
        # The UCI file ships with two sheets (Year 2009-2010, Year 2010-2011)
        sheets = pd.read_excel(filepath, sheet_name=None)
        df = pd.concat(sheets.values(), ignore_index=True)
    elif filepath.suffix == ".csv":
        df = pd.read_csv(filepath, encoding="utf-8", low_memory=False)
    else:
        raise ValueError(f"Unsupported file format: {filepath.suffix}")

    print(f"[preprocessing] Raw shape: {df.shape}")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rename columns, drop bad rows, and engineer base fields.
    Returns a clean DataFrame.
    """
    # --- rename ---
    df = df.rename(columns=COLUMN_MAP)

    # --- drop rows missing critical fields ---
    before = len(df)
    df = df.dropna(subset=["vendor_id", "invoice_id", "invoice_date"])
    print(f"[preprocessing] Dropped {before - len(df)} rows with null vendor / invoice / date")

    # --- type casting ---
    df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")
    df["vendor_id"]    = df["vendor_id"].astype(str).str.strip()
    df["invoice_id"]   = df["invoice_id"].astype(str).str.strip()
    df["quantity"]     = pd.to_numeric(df["quantity"],   errors="coerce").fillna(0)
    df["unit_price"]   = pd.to_numeric(df["unit_price"], errors="coerce").fillna(0)

    # --- remove returns / credit notes (negative quantity or price) ---
    df = df[(df["quantity"] > 0) & (df["unit_price"] > 0)]

    # --- derive invoice_amount (line-item total) ---
    df["invoice_amount"] = df["quantity"] * df["unit_price"]

    # --- collapse line items → one row per invoice ---
    df = (
        df.groupby(["invoice_id", "vendor_id", "invoice_date", "country"], as_index=False)
        .agg(
            total_amount   = ("invoice_amount", "sum"),
            num_line_items = ("item_code",      "count"),
            avg_unit_price = ("unit_price",     "mean"),
        )
    )

    # --- final cleanup ---
    df = df.dropna(subset=["invoice_date"])
    df = df.sort_values(["vendor_id", "invoice_date"]).reset_index(drop=True)

    print(f"[preprocessing] Clean shape (one row per invoice): {df.shape}")
    return df


def load_and_clean(filepath: str | Path) -> pd.DataFrame:
    """Convenience wrapper: load → clean in one call."""
    raw = load_raw(filepath)
    return clean(raw)


# ---------------------------------------------------------------------------
# Quick smoke-test  (run: python -m utils.preprocessing)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/online_retail_II.xlsx"
    df = load_and_clean(path)
    print(df.dtypes)
    print(df.head())