import json
from pathlib import Path
import warnings
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import (
    LinearRegression,
    RANSACRegressor,
    HuberRegressor,
    TheilSenRegressor,
)
from sklearn.metrics import mean_absolute_error

# =========================
# EDIT YOUR SETTINGS HERE
# =========================
CONFIG: Dict = {
    # ---- Data ----
    "csv_path": "./BTCUSDT86400.csv",   # path to your CSV
    "date_col": "Date",                 # e.g. "Date" or "open_time"
    "price_col": "Close",               # e.g. "Close" or "close"
    "date_is_epoch_ms": False,          # True if date_col is epoch milliseconds
    "alt_ohlc_lowercase": True,         # map open/high/low/close to OHLC if lowercase

    # Optional resampling rule (None, 'D','W','M', etc.). Uses last Close of each period.
    "resample_rule": None,

    # ---- Model search ----
    "models": ["RANSAC", "Huber", "TheilSen"],   # any of: RANSAC, Huber, TheilSen, Linear
    "lookbacks": [0, 90, 180, 365],              # 0 = full history, else last N points
    "ransac_tol": 0.012,                         # residual threshold fraction of median price

    # ---- Channel ----
    "swing_window": 6,                           # larger = stricter swing highs/lows

    # ---- Output ----
    "out_path": None,                            # None -> next to CSV with suffix .ml_trend.png
    "title": "Automated ML Trend Channel",
    # ---- Fit control ----
    "fit_mode": "selection_only",          # "auto" | "selection_only" | "fixed_window"
    "fixed_window_n": 120,       # only used when fit_mode == "fixed_window"
    "force_model": None,         # None or one of: "RANSAC","Huber","TheilSen","Linear"

    # ---- Optional slicing ----
    "start_date": "2019-01-01",          # e.g. "2023-01-01" (inclusive)
    "end_date": "2019-06-30",            # e.g. "2024-12-31" (inclusive)
    "start_idx": None,           # alternatively, slice by row index (0-based)
    "end_idx": None,             # inclusive index; None means to the end
    "use_last_n": None,          # e.g. 250 -> only last 250 rows (applied after date/index slice)

}

# =========================
# Implementation
# =========================

@dataclass
class FitSummary:
    name: str
    slope: float
    intercept: float
    start_idx: int
    end_idx: int
    score: float
    inlier_mask: np.ndarray


def _coerce_numeric(df: pd.DataFrame, cols: List[str]) -> None:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")


def _make_ransac(residual_threshold: float, random_state: int = 42) -> RANSACRegressor:
    """
    Create a RANSACRegressor compatible with both old and new scikit-learn APIs.
    Newer versions use `estimator=`, older ones used `base_estimator=`.
    """
    lr = LinearRegression()
    try:
        # New API (scikit-learn >= 1.1)
        return RANSACRegressor(
            estimator=lr,
            residual_threshold=residual_threshold,
            min_samples=0.5,
            random_state=random_state,
        )
    except TypeError:
        # Old API fallback
        return RANSACRegressor(
            base_estimator=lr,  # type: ignore[arg-type]
            residual_threshold=residual_threshold,
            min_samples=0.5,
            random_state=random_state,
        )


def load_prices(cfg: Dict) -> pd.DataFrame:
    path = cfg["csv_path"]
    date_col = cfg["date_col"]
    price_col = cfg["price_col"]
    df = pd.read_csv(path)

    # Optionally map lowercase ohlc names
    if cfg.get("alt_ohlc_lowercase", False):
        mapping = {
            "open_time": "open_time",
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "date": "Date",
        }
        for k, v in mapping.items():
            if k in df.columns and v not in df.columns:
                df.rename(columns={k: v}, inplace=True)

    # Ensure date/price columns exist (after potential renaming)
    if date_col not in df.columns:
        for cand in [date_col, "Date", "date", "open_time", "timestamp", "time"]:
            if cand in df.columns:
                date_col = cand
                break
    if price_col not in df.columns:
        for cand in [price_col, "Close", "close"]:
            if cand in df.columns:
                price_col = cand
                break

    # Parse dates
    if cfg.get("date_is_epoch_ms", False):
        df["Date"] = pd.to_datetime(df[date_col], unit="ms", errors="coerce")
    else:
        df["Date"] = pd.to_datetime(df[date_col], errors="coerce")

    # Coerce numerics; set canonical Close
    _coerce_numeric(df, ["Open", "High", "Low", "Close", price_col])
    df["Close"] = df[price_col]

    # Clean and sort
    df = df.dropna(subset=["Date", "Close"]).sort_values("Date").reset_index(drop=True)

    # Optional resampling
    rule = cfg.get("resample_rule")
    if rule:
        ohlc = df.set_index("Date")[["Close"]]
        df = ohlc.resample(rule).last().dropna().reset_index()

    return df


def detect_swings(arr: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray]:
    n = len(arr)
    w = max(1, window)
    hi = np.zeros(n, dtype=bool)
    lo = np.zeros(n, dtype=bool)
    for i in range(n):
        l = max(0, i - w)
        r = min(n, i + w + 1)
        seg = arr[l:r]
        if arr[i] == np.max(seg):
            hi[i] = True
        if arr[i] == np.min(seg):
            lo[i] = True
    if not hi.any():
        hi[np.argmax(arr)] = True
    if not lo.any():
        lo[np.argmin(arr)] = True
    return hi, lo


def fit_linear(x: np.ndarray, y: np.ndarray, name: str, ransac_tol: float):
    if name == "RANSAC":
        scale = max(1e-8, float(np.nanmedian(np.abs(y))))
        resid = ransac_tol * scale
        ransac = _make_ransac(residual_threshold=resid, random_state=42)
        ransac.fit(x.reshape(-1, 1), y)
        m = float(ransac.estimator_.coef_[0])
        b = float(ransac.estimator_.intercept_)
        inliers = ransac.inlier_mask_
        if inliers is None:
            inliers = np.ones_like(y, dtype=bool)
        return m, b, inliers

    elif name == "Huber":
        est = HuberRegressor().fit(x.reshape(-1, 1), y)
        return float(est.coef_[0]), float(est.intercept_), np.ones_like(y, dtype=bool)

    elif name == "TheilSen":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est = TheilSenRegressor().fit(x.reshape(-1, 1), y)
        return float(est.coef_[0]), float(est.intercept_), np.ones_like(y, dtype=bool)

    else:  # "Linear"
        est = LinearRegression().fit(x.reshape(-1, 1), y)
        return float(est.coef_[0]), float(est.intercept_), np.ones_like(y, dtype=bool)


def search_best(close: np.ndarray, lookbacks: List[int], models: List[str], ransac_tol: float) -> FitSummary:
    n = len(close)
    x = np.arange(n).astype(float)
    best: Optional[FitSummary] = None
    for lb in lookbacks:
        start = 0 if lb <= 0 or lb >= n else n - lb
        x_sub = x[start:]
        y_sub = close[start:]
        for name in models:
            m, b, inliers = fit_linear(x_sub, y_sub, name, ransac_tol)
            # map inliers to global mask
            mask_global = np.zeros(n, dtype=bool)
            mask_global[start:] = inliers
            idxs = np.where(mask_global)[0]
            if idxs.size < 2:
                score = 1e9
                st, en = start, n - 1
            else:
                st, en = int(idxs.min()), int(idxs.max())
                if name == "RANSAC":
                    score = mean_absolute_error(y_sub[inliers], (m * x_sub + b)[inliers])
                else:
                    score = mean_absolute_error(y_sub, m * x_sub + b)
                # mild penalty for longer spans to avoid trivial overfit
                score += 0.0001 * np.log1p(en - st + 1)
            summary = FitSummary(
                name=f"{name}@{lb if lb > 0 else 'full'}",
                slope=m,
                intercept=b,
                start_idx=st,
                end_idx=en,
                score=score,
                inlier_mask=mask_global,
            )
            if best is None or summary.score < best.score:
                best = summary
    return best


def build_channel(x: np.ndarray, highs: np.ndarray, lows: np.ndarray, slope: float, window: int):
    hi_mask_all, lo_mask_all = detect_swings(highs, window), detect_swings(lows, window)
    hi_mask = hi_mask_all[0]
    lo_mask = lo_mask_all[1]
    highs_sw = np.where(hi_mask, highs, -np.inf)
    lows_sw = np.where(lo_mask, lows, np.inf)
    b_upper = float(np.max(highs_sw - slope * x))
    b_lower = float(np.min(lows_sw - slope * x))
    return b_upper, b_lower


def plot(df: pd.DataFrame, best: FitSummary, b_upper: float, b_lower: float, title: str, out_path: Optional[str]):
    x = np.arange(len(df)).astype(float)
    dates = df["Date"]
    y = df["Close"].to_numpy()

    y_tr = best.slope * x + best.intercept
    y_up = best.slope * x + b_upper
    y_lo = best.slope * x + b_lower
    y_mid = best.slope * x + (b_upper + b_lower) / 2

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(dates, y, linewidth=1, label="Close")
    ax.plot(dates, y_tr, linewidth=2, label=f"Trend {best.name}")
    ax.plot(dates, y_up, linewidth=1, label="Upper")
    ax.plot(dates, y_lo, linewidth=1, label="Lower")
    ax.plot(dates, y_mid, linewidth=1, linestyle="--", label="Mid")
    ax.axvspan(dates.iloc[best.start_idx], dates.iloc[best.end_idx], alpha=0.1, label="Selected span")

    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.grid(True, linestyle=":")
    ax.legend()
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=160)
    return fig

def _slice_by_date_only(df: pd.DataFrame, sd, ed) -> pd.DataFrame:
    if sd is None and ed is None:
        return df
    if sd is not None:
        sdp = pd.to_datetime(sd, errors='coerce')
        if pd.notna(sdp):
            df = df[df['Date'] >= sdp]
    if ed is not None:
        edp = pd.to_datetime(ed, errors='coerce')
        if pd.notna(edp):
            df = df[df['Date'] <= edp]
    return df.reset_index(drop=True)


def _apply_fit_window(df: pd.DataFrame, fit_mode: str, fixed_n: int) -> pd.DataFrame:
    """Apply fit window AFTER date/index slicing, BEFORE fitting."""
    if fit_mode == "fixed_window":
        n = int(fixed_n)
        if n > 0 and len(df) > n:
            return df.tail(n).reset_index(drop=True)
    # selection_only uses df as-is; auto also uses df as-is (search_best handles lookbacks)
    return df

def main(cfg: Dict):
    fit_mode = cfg.get("fit_mode", "auto") 
    if fit_mode == "selection_only": 
        df = load_prices(cfg)
        df = _slice_by_date_only(df, cfg.get("start_date"), cfg.get("end_date"))
    else:
        df = load_prices(cfg)
        df = _apply_fit_window(df, fit_mode, cfg.get("fixed_window_n", 0))
    close = df["Close"].to_numpy()
    highs = df["High"].to_numpy() if "High" in df.columns else close
    lows = df["Low"].to_numpy() if "Low" in df.columns else close

    # Determine model list respecting force_model
    if cfg.get("force_model"):
        models = [cfg["force_model"]]
    else:
        models = cfg["models"]
    # Select search strategy
    fit_mode = cfg.get("fit_mode", "auto")
    if fit_mode == "selection_only":
        best = search_best(close, [0], models, cfg["ransac_tol"])  # only within selection
    elif fit_mode == "fixed_window":
        # df was already tailed to fixed_window_n; now just fit on that whole selection
        best = search_best(close, [0], models, cfg["ransac_tol"])  # single window
    else:
        best = search_best(close, cfg["lookbacks"], models, cfg["ransac_tol"])

    x = np.arange(len(df)).astype(float)
    b_upper, b_lower = build_channel(x, highs, lows, best.slope, cfg["swing_window"])

    # Decide output path
    out = cfg["out_path"]
    if out is None:
        out = str(Path(cfg["csv_path"]).with_suffix(".ml_trend.png"))

    plot(df, best, b_upper, b_lower, cfg["title"], out)

    result = {
        "model": best.name,
        "trend": {
            "slope": best.slope,
            "intercept": best.intercept,
            "start_idx": best.start_idx,
            "end_idx": best.end_idx,
        },
        "channel": {"b_upper": b_upper, "b_lower": b_lower},
        "out_image": out,
        "rows": len(df),
        "fit_mode": cfg.get("fit_mode", "auto"),
        "fixed_window_n": cfg.get("fixed_window_n", 0),
        "forced_model": cfg.get("force_model"),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(CONFIG)
