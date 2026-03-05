"""
model/train.py
--------------
Trains an Isolation Forest model on engineered invoice features.

Design decisions (and why):
----------------------------
1. Isolation Forest over DBSCAN / Autoencoder
   - DBSCAN needs a meaningful distance metric — hard to define across
     mixed features (z-scores, flags, ratios). Also doesn't scale well
     past ~100k rows without approximation tricks.
   - Autoencoders are powerful but require tuning a neural architecture
     for a tabular dataset with only 10 features — overkill, and the
     reconstruction error threshold is harder to explain to stakeholders.
   - IF is linear in complexity O(n log n), handles mixed-scale features
     well, and produces an interpretable path-length score.

2. Contamination parameter tuning
   - The default sklearn contamination=0.1 (10% anomalies) is almost
     always wrong for real datasets. We sweep a range and pick the value
     that maximises the separation between anomaly score distributions
     (inter-quartile range gap) rather than guessing.

3. Feature scaling
   - IF is tree-based and theoretically scale-invariant, but in practice
     features with very large ranges (e.g. inter_arrival_days can be 0–365)
     dominate random split selection. We apply RobustScaler (median/IQR
     based) which handles the heavy-tailed distributions in invoice data
     better than StandardScaler.

4. Evaluation without labels
   - We don't have ground-truth fraud labels, so standard metrics
     (precision/recall) don't apply. Instead we validate using:
       a) Score distribution — anomalies should form a distinct left tail
       b) Top-N manual inspection — sample the top 50 flagged invoices
          and check if they have multiple suspicious features co-occurring
       c) Contamination sensitivity — how stable are the top flagged
          invoices as we vary contamination from 0.01 to 0.10?
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

sys.path.append(str(Path(__file__).resolve().parents[1]))
from utils.preprocessing import load_and_clean
from features.engineer import build_features

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
MODEL_PATH    = ARTIFACTS_DIR / "if_model.joblib"
SCALER_PATH   = ARTIFACTS_DIR / "scaler.joblib"
META_PATH     = ARTIFACTS_DIR / "model_meta.json"


# ---------------------------------------------------------------------------
# Contamination tuning
# ---------------------------------------------------------------------------

def _score_contamination(X: np.ndarray, contamination: float) -> float:
    """
    Fit a quick IF and return the IQR gap between the bottom-10% scores
    and the middle 50% scores.

    A larger gap means the model is finding a more distinct anomaly cluster
    rather than just flagging random noise.
    """
    clf = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X)
    scores = clf.decision_function(X)  # higher = more normal

    bottom_10  = np.percentile(scores, 10)
    mid_median = np.median(scores)
    return float(mid_median - bottom_10)   # gap we want to maximise


def tune_contamination(
    X: np.ndarray,
    candidates: list[float] | None = None,
) -> float:
    """
    Sweep contamination candidates and return the best value.
    """
    if candidates is None:
        candidates = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10]

    print("[train] Tuning contamination parameter ...")
    results = {}
    for c in candidates:
        gap = _score_contamination(X, c)
        results[c] = gap
        print(f"  contamination={c:.2f}  →  IQR gap={gap:.4f}")

    best = max(results, key=results.get)
    print(f"[train] Best contamination: {best} (gap={results[best]:.4f})")
    return best


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(
    df: pd.DataFrame,
    feature_cols: list[str],
    contamination: float | None = None,
) -> tuple:
    """
    Scale features, optionally tune contamination, fit final model.

    Returns: (fitted_model, fitted_scaler, best_contamination, eval_dict)
    """
    X_raw = df[feature_cols].values

    # --- scale ---
    scaler  = RobustScaler()
    X       = scaler.fit_transform(X_raw)

    # --- contamination ---
    if contamination is None:
        contamination = tune_contamination(X)

    # --- final model (more trees for stability) ---
    print(f"[train] Fitting final model  contamination={contamination} ...")
    model = IsolationForest(
        n_estimators=300,
        contamination=contamination,
        max_samples="auto",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X)

    # --- evaluation (unsupervised) ---
    scores      = model.decision_function(X)   # higher = more normal
    predictions = model.predict(X)             # -1 = anomaly, 1 = normal

    n_anomalies = (predictions == -1).sum()
    eval_dict   = {
        "n_invoices":          int(len(df)),
        "n_anomalies_flagged": int(n_anomalies),
        "anomaly_rate_pct":    round(n_anomalies / len(df) * 100, 2),
        "score_mean":          round(float(np.mean(scores)), 4),
        "score_std":           round(float(np.std(scores)), 4),
        "score_p5":            round(float(np.percentile(scores, 5)), 4),
        "score_p95":           round(float(np.percentile(scores, 95)), 4),
        "contamination_used":  contamination,
        "features":            feature_cols,
    }

    print("\n[train] ── Evaluation summary ──────────────────────────────")
    for k, v in eval_dict.items():
        print(f"  {k:<28} {v}")

    return model, scaler, contamination, eval_dict


# ---------------------------------------------------------------------------
# Stability check — how consistent are top-flagged invoices?
# ---------------------------------------------------------------------------

def contamination_stability_check(
    df: pd.DataFrame,
    feature_cols: list[str],
    X_scaled: np.ndarray,
    top_n: int = 50,
) -> float:
    """
    Run IF at contamination 0.02 and 0.07, check what % of the top-N
    flagged invoices overlap.

    High overlap (>70%) = model is finding real structure, not noise.
    Low overlap         = anomaly detection is unstable; features may
                          need revisiting.
    """
    print("\n[train] Running contamination stability check ...")
    flagged_sets = []
    for c in [0.02, 0.07]:
        clf = IsolationForest(n_estimators=200, contamination=c, random_state=42, n_jobs=-1)
        clf.fit(X_scaled)
        scores = clf.decision_function(X_scaled)
        top_idx = set(np.argsort(scores)[:top_n])
        flagged_sets.append(top_idx)

    overlap = len(flagged_sets[0] & flagged_sets[1]) / top_n
    print(f"  Top-{top_n} overlap between c=0.02 and c=0.07: {overlap*100:.1f}%")
    if overlap >= 0.70:
        print("  ✓ Stable — model is detecting consistent structure")
    else:
        print("  ⚠ Low stability — consider revisiting feature distributions")
    return overlap


# ---------------------------------------------------------------------------
# Top-N suspicious invoices report
# ---------------------------------------------------------------------------

def top_suspicious_invoices(
    df: pd.DataFrame,
    model: IsolationForest,
    scaler: RobustScaler,
    feature_cols: list[str],
    n: int = 20,
) -> pd.DataFrame:
    """
    Return the top-N most anomalous invoices with their feature values
    for manual inspection / audit logging.
    """
    X      = scaler.transform(df[feature_cols].values)
    scores = model.decision_function(X)

    df = df.copy()
    df["anomaly_score_raw"] = scores
    df["anomaly_score"]     = _normalise_score(scores)
    df["risk_label"]        = df["anomaly_score"].apply(_risk_label)

    top = (
        df.nsmallest(n, "anomaly_score_raw")
          [["invoice_id", "vendor_id", "invoice_date", "total_amount",
            "anomaly_score", "risk_label"] + feature_cols]
    )
    return top


def _normalise_score(raw_scores: np.ndarray) -> np.ndarray:
    """
    Convert IF decision_function output (higher=normal) to a 0–1 anomaly
    score (higher=more anomalous) using min-max normalisation.
    """
    inverted = -raw_scores
    mn, mx   = inverted.min(), inverted.max()
    if mx == mn:
        return np.zeros_like(inverted)
    return (inverted - mn) / (mx - mn)


def _risk_label(score: float) -> str:
    if score >= 0.75:
        return "High"
    elif score >= 0.45:
        return "Medium"
    return "Low"


# ---------------------------------------------------------------------------
# Save / load helpers
# ---------------------------------------------------------------------------

def save_artifacts(model, scaler, eval_dict: dict) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model,  MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    with open(META_PATH, "w") as f:
        json.dump(eval_dict, f, indent=2)
    print(f"\n[train] Artifacts saved to {ARTIFACTS_DIR}/")
    print(f"  Model  : {MODEL_PATH}")
    print(f"  Scaler : {SCALER_PATH}")
    print(f"  Meta   : {META_PATH}")


def load_artifacts():
    """Load model + scaler + metadata for inference."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No trained model found at {MODEL_PATH}. Run train.py first."
        )
    model  = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    with open(META_PATH) as f:
        meta = json.load(f)
    return model, scaler, meta


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Invoice Fraud IF model")
    parser.add_argument("data_path", help="Path to raw dataset (.xlsx or .csv)")
    parser.add_argument(
        "--contamination", type=float, default=None,
        help="IF contamination (0–0.5). If omitted, auto-tuned."
    )
    parser.add_argument(
        "--top-n", type=int, default=20,
        help="Number of top suspicious invoices to print after training"
    )
    args = parser.parse_args()

    # pipeline
    clean_df            = load_and_clean(args.data_path)
    featured_df, f_cols = build_features(clean_df)

    model, scaler, best_c, eval_dict = train(
        featured_df, f_cols, contamination=args.contamination
    )

    # stability check
    X_scaled = scaler.transform(featured_df[f_cols].values)
    contamination_stability_check(featured_df, f_cols, X_scaled)

    # top suspicious
    print(f"\n[train] Top {args.top_n} most suspicious invoices:")
    top = top_suspicious_invoices(featured_df, model, scaler, f_cols, n=args.top_n)
    print(top.to_string(index=False))

    # save
    save_artifacts(model, scaler, eval_dict)