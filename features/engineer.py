"""
features/engineer.py
--------------------
Feature engineering for invoice fraud / anomaly detection.

Features are grouped into 4 families:

  1. Vendor-relative amount signals
     - z-score of invoice amount vs that vendor's rolling history
     - amount-to-90d-median ratio  (catches slow-burn inflation attacks)

  2. Temporal behaviour signals
     - inter-arrival time (days between invoices per vendor)
     - inter-arrival coefficient of variation  (irregular cadence = suspicious)
     - day-of-week flag  (weekend invoices are rare in B2B procurement)
     - velocity burst score  (# invoices in last 7 days vs vendor's usual rate)

  3. Structural / formatting signals
     - round-number bias score  (fraudsters anchor to round totals)
     - line-item sparsity  (single-line invoices with huge amounts)

  4. Vendor-level drift signals
     - country switch flag  (vendor invoicing from a new country)
     - Benford's Law deviation  (first-digit distribution of amounts)

Design notes
------------
- All features are computed per-vendor using only information available
  *before* the current invoice (no data leakage from future rows).
- Rolling windows use min_periods=1 so early invoices still get a score
  rather than being silently dropped.
- Benford deviation is computed globally per vendor (not rolling) because
  it needs a minimum sample size to be meaningful; vendors with < 10
  invoices get a neutral score of 0.
"""

import numpy as np
import pandas as pd
from typing import Optional


# ---------------------------------------------------------------------------
# 1. Vendor-relative amount signals
# ---------------------------------------------------------------------------

def _vendor_amount_zscore(df: pd.DataFrame, window: int = 30) -> pd.Series:
    """
    Rolling z-score of total_amount within each vendor's history.

    We use a *lagged* rolling mean/std (shift(1)) so the current invoice
    is never included in its own baseline — this is the leakage trap most
    implementations fall into.
    """
    def _rolling_zscore(group: pd.DataFrame) -> pd.Series:
        amt = group["total_amount"]
        roll_mean = amt.shift(1).rolling(window, min_periods=1).mean()
        roll_std  = amt.shift(1).rolling(window, min_periods=1).std().fillna(1e-6)
        roll_std  = roll_std.replace(0, 1e-6)
        return (amt - roll_mean) / roll_std

    return (
        df.groupby("vendor_id", group_keys=False)
          .apply(_rolling_zscore)
          .rename("amount_zscore")
    )


def _amount_to_90d_median_ratio(df: pd.DataFrame) -> pd.Series:
    """
    Ratio of current invoice amount to vendor's 90-day rolling median.

    Catches slow-burn fraud where amounts creep up gradually — z-score
    misses this because the window adapts, but a fixed median ratio holds
    the baseline steady.

    Values > 3 are strongly suspicious; < 0.1 may indicate duplicate
    suppression or partial invoice splitting.
    """
    def _ratio(group: pd.DataFrame) -> pd.Series:
        amt = group["total_amount"]
        median_90 = amt.shift(1).rolling(90, min_periods=1).median().replace(0, np.nan)
        return (amt / median_90).fillna(1.0)

    return (
        df.groupby("vendor_id", group_keys=False)
          .apply(_ratio)
          .rename("amount_to_90d_median_ratio")
    )


# ---------------------------------------------------------------------------
# 2. Temporal behaviour signals
# ---------------------------------------------------------------------------

def _inter_arrival_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns two columns:
      - inter_arrival_days : days since this vendor's last invoice
      - inter_arrival_cv   : rolling coefficient of variation of those gaps
                             (high CV = erratic submission pattern)
    """
    def _per_vendor(group: pd.DataFrame) -> pd.DataFrame:
        dates   = group["invoice_date"]
        gaps    = dates.diff().dt.days.fillna(0)
        roll_cv = (
            gaps.shift(1)
                .rolling(10, min_periods=2)
                .apply(lambda x: x.std() / (x.mean() + 1e-6), raw=True)
                .fillna(0)
        )
        return pd.DataFrame(
            {"inter_arrival_days": gaps, "inter_arrival_cv": roll_cv},
            index=group.index,
        )

    return (
        df.groupby("vendor_id", group_keys=False)
          .apply(_per_vendor)
    )


def _weekend_flag(df: pd.DataFrame) -> pd.Series:
    """
    1 if the invoice was submitted on a Saturday or Sunday, else 0.

    B2B procurement invoices almost never land on weekends in legitimate
    operations. A weekend submission isn't fraud by itself, but it's a
    meaningful co-feature when combined with other signals.
    """
    return df["invoice_date"].dt.dayofweek.isin([5, 6]).astype(int).rename("is_weekend")


def _velocity_burst_score(df: pd.DataFrame, window_days: int = 7) -> pd.Series:
    """
    Number of invoices this vendor submitted in the last `window_days` days,
    normalised by their historical daily rate.

    Score > 3 means the vendor is submitting 3× faster than usual — a
    classic signal of invoice stuffing before a period close.
    """
    def _burst(group: pd.DataFrame) -> pd.Series:
        dates = group["invoice_date"]
        scores = []
        historical_rate = []

        for i, (idx, dt) in enumerate(dates.items()):
            window_start = dt - pd.Timedelta(days=window_days)
            recent_count = ((dates[:i] >= window_start) & (dates[:i] < dt)).sum()

            if i >= 2:
                total_span = (dt - dates.iloc[0]).days or 1
                avg_daily  = (i) / total_span
                score      = recent_count / (avg_daily * window_days + 1e-6)
            else:
                score = 0.0

            scores.append(score)

        return pd.Series(scores, index=group.index, name="velocity_burst_score")

    return (
        df.groupby("vendor_id", group_keys=False)
          .apply(_burst)
    )


# ---------------------------------------------------------------------------
# 3. Structural / formatting signals
# ---------------------------------------------------------------------------

def _round_number_bias(df: pd.DataFrame) -> pd.Series:
    """
    Score reflecting how "round" an invoice total is.

    Behavioural economics research shows fraudsters anchor to round numbers
    (e.g. 500.00, 10000.00) because fabricated amounts are cognitively
    easier to invent than precise ones.

    Score is 1 if divisible by 1000, 0.75 by 500, 0.5 by 100, 0.25 by 10,
    else 0. We cap the score at 1.
    """
    amt = df["total_amount"]
    score = pd.Series(0.0, index=df.index)
    score = score.where((amt % 10   != 0), score + 0.25)
    score = score.where((amt % 100  != 0), score + 0.25)
    score = score.where((amt % 500  != 0), score + 0.25)
    score = score.where((amt % 1000 != 0), score + 0.25)
    return score.clip(0, 1).rename("round_number_bias")


def _line_item_sparsity(df: pd.DataFrame) -> pd.Series:
    """
    Ratio of total_amount to num_line_items.

    A legitimate invoice for a large amount tends to have many line items.
    A single-line invoice for ₹50,000+ is structurally suspicious —
    it's the classic "consulting fee" fraud pattern.

    We log-transform to compress the scale.
    """
    ratio = df["total_amount"] / (df["num_line_items"].replace(0, 1))
    return np.log1p(ratio).rename("line_item_sparsity")


# ---------------------------------------------------------------------------
# 4. Vendor-level drift signals
# ---------------------------------------------------------------------------

def _country_switch_flag(df: pd.DataFrame) -> pd.Series:
    """
    1 if this invoice comes from a country different to this vendor's
    most frequent country in their prior history, else 0.

    Mid-relationship country changes are rare in legitimate procurement
    and may indicate account takeover or identity spoofing.
    """
    def _switch(group: pd.DataFrame) -> pd.Series:
        flags = [0]  # first invoice has no history to compare against
        seen  = [group["country"].iloc[0]]

        for country in group["country"].iloc[1:]:
            mode_so_far = max(set(seen), key=seen.count)
            flags.append(int(country != mode_so_far))
            seen.append(country)

        return pd.Series(flags, index=group.index, name="country_switch_flag")

    return (
        df.groupby("vendor_id", group_keys=False)
          .apply(_switch)
    )


def _benford_deviation(df: pd.DataFrame) -> pd.Series:
    """
    Per-vendor deviation of first-digit distribution from Benford's Law.

    Benford's Law states that in naturally occurring numerical data,
    the leading digit d appears with probability log10(1 + 1/d).
    Fabricated amounts tend to deviate from this distribution.

    We compute the Mean Absolute Deviation (MAD) between observed and
    expected first-digit frequencies per vendor.

    Vendors with < 10 invoices get a neutral score of 0.0.
    """
    benford_expected = np.array([
        np.log10(1 + 1 / d) for d in range(1, 10)
    ])  # probabilities for digits 1–9

    def _first_digit(x: float) -> Optional[int]:
        s = str(abs(int(x)))
        return int(s[0]) if s and s[0].isdigit() else None

    vendor_scores = {}
    for vendor, group in df.groupby("vendor_id"):
        if len(group) < 10:
            vendor_scores[vendor] = 0.0
            continue

        digits = group["total_amount"].apply(_first_digit).dropna().astype(int)
        observed = np.array([
            (digits == d).mean() for d in range(1, 10)
        ])
        mad = np.mean(np.abs(observed - benford_expected))
        vendor_scores[vendor] = mad

    return df["vendor_id"].map(vendor_scores).rename("benford_deviation").fillna(0.0)


# ---------------------------------------------------------------------------
# Master pipeline
# ---------------------------------------------------------------------------

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run all feature families on a cleaned invoice DataFrame.

    Input  : output of utils.preprocessing.load_and_clean()
    Output : original DataFrame + all engineered feature columns
             (rows with NaN features are dropped with a warning)
    """
    print("[features] Engineering features ...")

    df = df.copy().sort_values(["vendor_id", "invoice_date"]).reset_index(drop=True)

    # family 1 — amount
    df["amount_zscore"]              = _vendor_amount_zscore(df)
    df["amount_to_90d_median_ratio"] = _amount_to_90d_median_ratio(df)

    # family 2 — temporal
    temporal                         = _inter_arrival_features(df)
    df["inter_arrival_days"]         = temporal["inter_arrival_days"]
    df["inter_arrival_cv"]           = temporal["inter_arrival_cv"]
    df["is_weekend"]                 = _weekend_flag(df)
    df["velocity_burst_score"]       = _velocity_burst_score(df)

    # family 3 — structural
    df["round_number_bias"]          = _round_number_bias(df)
    df["line_item_sparsity"]         = _line_item_sparsity(df)

    # family 4 — drift
    df["country_switch_flag"]        = _country_switch_flag(df)
    df["benford_deviation"]          = _benford_deviation(df)

    feature_cols = [
        "amount_zscore",
        "amount_to_90d_median_ratio",
        "inter_arrival_days",
        "inter_arrival_cv",
        "is_weekend",
        "velocity_burst_score",
        "round_number_bias",
        "line_item_sparsity",
        "country_switch_flag",
        "benford_deviation",
    ]

    before = len(df)
    df = df.dropna(subset=feature_cols)
    dropped = before - len(df)
    if dropped:
        print(f"[features] Dropped {dropped} rows with NaN features")

    print(f"[features] Final shape: {df.shape} | Features: {len(feature_cols)}")
    return df, feature_cols


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    sys.path.append(".")
    from utils.preprocessing import load_and_clean

    path = sys.argv[1] if len(sys.argv) > 1 else "data/online_retail_II.xlsx"
    clean_df        = load_and_clean(path)
    featured_df, _  = build_features(clean_df)
    print(featured_df.tail())
    print(featured_df.describe())