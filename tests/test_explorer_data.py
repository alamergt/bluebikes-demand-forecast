"""The explorer's day files must agree with the evaluated test results (skipped if not generated)."""
import json

import numpy as np
import pandas as pd
import pytest

from src.config import RESULTS, ROOT

EX = ROOT / "docs" / "data" / "explorer"


@pytest.mark.skipif(not (EX / "days.json").exists() or not (RESULTS / "test" / "daily.csv").exists(),
                    reason="explorer data or test results not generated")
def test_explorer_days_match_daily_results():
    daily = pd.read_csv(RESULTS / "test" / "daily.csv", parse_dates=["date"]).set_index("date")
    days = json.loads((EX / "days.json").read_text())
    assert len(days) == len(daily)
    for d in days[::10]:
        f = json.loads((EX / f"{d}.json").read_text())
        y, m, b = (np.array(f[k]) for k in ("y", "m", "b"))
        ok = y >= 0
        row = daily.loc[pd.Timestamp(d)]
        assert y[ok].sum() == row.pickups
        assert np.abs(m[ok] / 10 - y[ok]).mean() == pytest.approx(row.mae_model, abs=0.01)   # 1-decimal rounding
        assert np.abs(b[ok] / 10 - y[ok]).mean() == pytest.approx(row.mae_base, abs=0.01)
