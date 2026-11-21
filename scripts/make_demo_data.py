"""Generate examples/sales_demo.csv: daily sales with weekly + yearly seasonality, promotions, and Eid/holiday bumps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "examples" / "sales_demo.csv"

# Approximate Eid / national holiday windows across 2024-2025
_EID_AND_HOLIDAY_DATES = {
    "2024-03-23",
    "2024-04-09", "2024-04-10", "2024-04-11", "2024-04-12",
    "2024-05-01",
    "2024-06-16", "2024-06-17", "2024-06-18", "2024-06-19",
    "2024-08-14",
    "2024-12-25",
    "2025-03-23",
    "2025-03-30", "2025-03-31", "2025-04-01", "2025-04-02",
    "2025-05-01",
    "2025-06-06", "2025-06-07", "2025-06-08", "2025-06-09",
    "2025-08-14",
    "2025-12-25",
}


def generate_sales_demo(out_path: Path = OUT_PATH, n_days: int = 730, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    t = np.arange(n_days, dtype=float)
    dow = dates.dayofweek.to_numpy(dtype=float)
    doy = dates.dayofyear.to_numpy(dtype=float)

    # Trend + weekly seasonality (weekend shopping peak) + yearly seasonality
    trend = 220.0 + 0.18 * t
    weekly = 35.0 * np.sin(2 * np.pi * dow / 7.0) + np.where(dow >= 5, 42.0, 0.0)
    yearly = 28.0 * np.sin(2 * np.pi * doy / 365.25) - 14.0 * np.cos(4 * np.pi * doy / 365.25)

    # Scheduled promotions (payday weekends + flash campaigns)
    promo = (((dates.day <= 5) & (dow >= 4)) | ((t.astype(int) % 21) == 0)).astype(int)
    is_eid_or_holiday = np.array(
        [1 if d.strftime("%Y-%m-%d") in _EID_AND_HOLIDAY_DATES else 0 for d in dates], dtype=int
    )
    noise = rng.normal(0.0, 6.5, size=n_days)
    sales = np.round(trend + weekly + yearly + 55.0 * promo + 95.0 * is_eid_or_holiday + noise, 2)

    df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "promotion": promo,
            "is_holiday": is_eid_or_holiday,
            "sales": np.maximum(sales, 20.0),
        }
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


if __name__ == "__main__":
    frame = generate_sales_demo()
    print(f"Wrote {len(frame)} rows to {OUT_PATH}")
