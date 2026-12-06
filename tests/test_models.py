"""Model tests: unexpected inputs, unknown stations, and an end-to-end integration test
(features -> baselines -> three models -> metrics) on small synthetic data."""
import numpy as np
import pandas as pd
import pytest

from src.baselines import predict as baseline_predict
from src.features import FEATURES
from src.metrics import mae, poisson_deviance
from src.models import MODELS, check_input

IDX = {c: i for i, c in enumerate(FEATURES)}


def synthetic(n_days=60, n_stations=6, seed=0):
    """Hourly rows where demand depends on station, hour and rain: learnable by every model."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_days):
        rain = rng.random() < 0.3
        for s in range(n_stations):
            for h in range(24):
                base = (1 + s) * (2.5 if h in (8, 17) else 0.4 if 7 <= h <= 20 else 0.05)
                rows.append((s, d, h, rain, rng.poisson(base * (0.4 if rain else 1.0))))
    df = pd.DataFrame(rows, columns=["station", "day", "hour", "rain", "y"])
    X = np.zeros((len(df), len(FEATURES)), dtype="float32")
    X[:, IDX["station"]] = df.station
    X[:, IDX["hour"]] = df.hour
    X[:, IDX["dow"]] = df.day % 7
    X[:, IDX["weekend"]] = (df.day % 7 >= 5)
    X[:, IDX["month"]] = 6
    X[:, IDX["fc_precipitation"]] = df.rain * 3.0
    X[:, IDX["fc_precip_day"]] = df.rain * 20.0
    X[:, IDX["fc_temperature_2m"]] = 20
    X[:, IDX["lat"]] = 42.36 + df.station * 0.001
    X[:, IDX["lon"]] = -71.09
    X[:, IDX["capacity"]] = 15
    lag = df.groupby(["station", "hour"])["y"].shift(7).to_numpy()
    for c in ("lag24", "lag168", "avg4w", "hour_mean28", "day_lag1", "day_mean7"):
        X[:, IDX[c]] = lag
    X[:, IDX["sys_lag1"]] = 500
    X[:, IDX["sys_mean7"]] = 500
    return df, X, df.y.to_numpy().astype("float32")


def test_check_input_rejects_bad_inputs():
    _, X, _ = synthetic(n_days=3, n_stations=1)
    with pytest.raises(ValueError):
        check_input(X[:, :-1])                       # wrong number of columns
    bad = X.copy(); bad[0, IDX["fc_temperature_2m"]] = np.nan
    with pytest.raises(ValueError, match="fc_temperature_2m"):
        check_input(bad)                             # missing weather
    bad = X.copy(); bad[0, IDX["lag24"]] = -1
    with pytest.raises(ValueError):
        check_input(bad)                             # negative count
    bad = X.copy(); bad[0, IDX["hour"]] = 25
    with pytest.raises(ValueError):
        check_input(bad)                             # impossible hour
    ok = X.copy(); ok[0, IDX["lag24"]] = np.nan
    check_input(ok)                                  # missing lag is allowed


@pytest.mark.parametrize("name,kw", [("poisson_glm", {"alpha": 1e-4}),
                                     ("lightgbm", {"num_boost_round": 200, "min_data_in_leaf": 20}),
                                     ("neural_net", {"max_epochs": 30, "patience": 4, "hidden": 32, "batch": 256, "chunk": 5000})])
def test_end_to_end_models_beat_baseline_and_handle_unknown_station(name, kw):
    df, X, y = synthetic()
    tr, va = (df.day < 45).to_numpy(), (df.day >= 45).to_numpy()
    # baselines on the same rows
    meta = df.assign(dow=df.day % 7, weekend=(df.day % 7 >= 5).astype(int),
                     date=pd.Timestamp("2026-01-01") + pd.to_timedelta(df.day, unit="D"),
                     lag168=X[:, IDX["lag168"]])
    stations = pd.DataFrame({"lat": 42.36 + np.arange(6) * 0.001, "lon": -71.09})
    b = baseline_predict(meta, tr, stations)
    m = MODELS[name](**kw).fit(X[tr], y[tr], X[va], y[va], seed=0)
    p = m.predict(X[va])
    assert p.shape == (va.sum(),) and np.isfinite(p).all() and (p >= 0).all()
    # the synthetic demand depends on rain, which the average baseline ignores
    assert poisson_deviance(y[va], p) < poisson_deviance(y[va], b["hist_mean"][va])
    # a station never seen in training still gets a finite, non-negative prediction
    Xu = X[va][:24].copy(); Xu[:, IDX["station"]] = 999
    pu = m.predict(Xu)
    assert np.isfinite(pu).all() and (pu >= 0).all()


def test_hand_computed_baseline_on_synthetic():
    df, X, y = synthetic(n_days=14, n_stations=1)
    meta = df.assign(dow=df.day % 7, weekend=0, date=pd.Timestamp("2026-01-05") + pd.to_timedelta(df.day, unit="D"),
                     lag168=X[:, IDX["lag168"]])
    fit = (df.day < 7).to_numpy()
    b = baseline_predict(meta, fit, pd.DataFrame({"lat": [42.36], "lon": [-71.09]}))
    # day 7 has the same weekday as day 0, so the average equals day 0's count at each hour
    d7 = (df.day == 7).to_numpy()
    assert np.allclose(b["hist_mean"][d7], y[(df.day == 0).to_numpy()])
    assert mae(y[d7], b["last_week"][d7]) == pytest.approx(mae(y[d7], y[(df.day == 0).to_numpy()]))
