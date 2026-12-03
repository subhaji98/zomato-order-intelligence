"""Reusable Part A data-cleaning utilities."""
from __future__ import annotations

import re
import pandas as pd

def missing_cells(frame: pd.DataFrame) -> int:
    """Return the total number of missing cells in a dataframe."""
    return int(frame.isna().sum().sum())

def clean_orders(raw: pd.DataFrame):
    """
    Clean orders in the capstone's required order.
    Returns (clean_dataframe, audit_rows).
    """
    df = raw.copy()
    audit = []

    def record(step: str):
        audit.append({
            "step": step,
            "rows": int(len(df)),
            "missing_cells": missing_cells(df),
            "duplicate_rows": int(df.duplicated().sum()),
        })

    record("raw_input")

    # 1. Remove exact duplicate rows.
    df = df.drop_duplicates().copy()
    record("remove_exact_duplicates")

    # 2. Standardize city and weather strings.
    city = df["city"].astype("string").str.strip().str.title()
    df["city"] = city.replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace("NA", pd.NA)
    df["weather"] = df["weather"].astype("string").str.strip().str.lower()
    record("standardize_strings_and_weather_missing")

    # 3. Parse the two known timestamp formats separately.
    timestamp_text = df["order_ts"].astype("string").str.strip()
    iso_dates = pd.to_datetime(
        timestamp_text, format="%Y-%m-%d %H:%M", errors="coerce"
    )
    slash_dates = pd.to_datetime(
        timestamp_text, format="%d/%m/%Y %H:%M", errors="coerce"
    )
    df["order_ts"] = iso_dates.fillna(slash_dates)
    record("parse_both_timestamp_formats")

    # 4. Convert INR text (e.g. "INR 1,250") into numeric rupees.
    value_text = df["order_value_inr"].astype("string").str.strip()
    value_text = value_text.str.replace(r"^INR\s*", "", regex=True)
    value_text = value_text.str.replace(",", "", regex=False)
    df["order_value_inr"] = pd.to_numeric(value_text, errors="coerce")
    record("convert_order_value_to_numeric")

    # 5. Remove impossible item counts and negative distances.
    # Missing distances are retained for later train-only imputation.
    df = df.loc[
        (df["items"] >= 1)
        & (df["distance_km"].isna() | (df["distance_km"] >= 0))
    ].copy()
    record("remove_impossible_orders")

    df["order_ts"] = pd.to_datetime(df["order_ts"])
    return df.reset_index(drop=True), audit
