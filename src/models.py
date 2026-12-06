"""The three ML models behind one interface: fit(X, y, X_val, y_val) / predict(X).

All take the raw feature matrix (columns = features.FEATURES) and predict expected pickups.
Unknown stations (not seen in fitting) are handled explicitly by each model.
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import scipy.sparse as sp
import torch
from sklearn.linear_model import PoissonRegressor

from src.features import FEATURES

IDX = {c: i for i, c in enumerate(FEATURES)}
COUNT_FEATS = ["lag24", "lag168", "avg4w", "hour_mean28", "day_lag1", "day_mean7",
               "sys_lag1", "sys_mean7"]
MISSING_FLAG_FEATS = ["lag24", "lag168", "avg4w", "hour_mean28", "day_lag1", "day_mean7"]
NUMERIC = [c for c in FEATURES if c not in ("station", "hour", "dow", "month")]


def station_lookup(vocab: dict[int, int], stations: np.ndarray, unknown: int) -> np.ndarray:
    """Vectorized station-id -> vocabulary index; ids not in the vocabulary map to `unknown`."""
    size = max(max(vocab) + 1, int(np.nanmax(stations)) + 1 if len(stations) else 0)
    lut = np.full(size, unknown, dtype="int64")
    lut[list(vocab)] = list(vocab.values())
    return lut[stations.astype("int64")]


def check_input(X: np.ndarray, chunk: int = 1_000_000) -> None:
    """Reject inputs the models cannot score; NaNs are allowed only in lag features.
    Works in chunks so a memory-mapped matrix is never copied whole into RAM."""
    if X.ndim != 2 or X.shape[1] != len(FEATURES):
        raise ValueError(f"expected {len(FEATURES)} feature columns, got shape {X.shape}")
    allowed_nan = [IDX[c] for c in MISSING_FLAG_FEATS]
    others = np.setdiff1d(np.arange(X.shape[1]), allowed_nan)
    counts = [IDX[c] for c in COUNT_FEATS]
    for lo in range(0, len(X), chunk):
        B = np.asarray(X[lo:lo + chunk])
        nan_cols = np.isnan(B[:, others]).any(axis=0)
        if nan_cols.any():
            bad = [FEATURES[j] for j in others[nan_cols]]
            raise ValueError(f"missing values in {bad} (weather/calendar/station features are required)")
        if (B[:, counts] < 0).any():
            raise ValueError("negative count features")
        h = B[:, IDX["hour"]]
        if ((h < 0) | (h > 23)).any():
            raise ValueError("hour outside 0-23")


class NumericPrep:
    """log1p for counts, missing flags for lags, standardization; statistics from fitting data only."""

    def fit(self, X: np.ndarray) -> "NumericPrep":
        Z = self._raw(X)
        self.mean = np.nanmean(Z, axis=0)
        self.std = np.nanstd(Z, axis=0) + 1e-6
        return self

    def _raw(self, X: np.ndarray) -> np.ndarray:
        cols = []
        for c in NUMERIC:
            v = X[:, IDX[c]].astype("float32")
            cols.append(np.log1p(v) if c in COUNT_FEATS else v)
        return np.column_stack(cols)

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = (self._raw(X) - self.mean) / self.std
        flags = np.isnan(np.column_stack([X[:, IDX[c]] for c in MISSING_FLAG_FEATS]))
        Z = np.nan_to_num(Z, nan=0.0)
        return np.hstack([Z, flags.astype("float32")]).astype("float32")


# --------------------------------------------------------------------------- Poisson regression
class PoissonGLM:
    name = "poisson_glm"

    def __init__(self, alpha: float = 1e-4, max_iter: int = 300, **_):
        self.alpha, self.max_iter = alpha, max_iter

    def _design(self, X: np.ndarray) -> sp.csr_matrix:
        n = len(X)
        st = station_lookup(self.st_vocab, X[:, IDX["station"]], unknown=-1)
        known = st >= 0
        rows = np.arange(n)
        S = sp.csr_matrix((np.ones(known.sum()), (rows[known], st[known])),
                          shape=(n, len(self.st_vocab)))
        hw = (X[:, IDX["hour"]] + 24 * X[:, IDX["weekend"]]).astype(int)
        HW = sp.csr_matrix((np.ones(n), (rows, hw)), shape=(n, 48))
        DW = sp.csr_matrix((np.ones(n), (rows, X[:, IDX["dow"]].astype(int))), shape=(n, 7))
        MO = sp.csr_matrix((np.ones(n), (rows, X[:, IDX["month"]].astype(int) - 1)), shape=(n, 12))
        return sp.hstack([S, HW, DW, MO, sp.csr_matrix(self.prep.transform(X))], format="csr")

    def fit(self, X, y, X_val=None, y_val=None, seed: int = 0):
        check_input(X)
        self.st_vocab = {int(s): i for i, s in enumerate(np.unique(X[:, IDX["station"]]))}
        self.prep = NumericPrep().fit(X)
        self.model = PoissonRegressor(alpha=self.alpha, max_iter=self.max_iter, solver="lbfgs")
        self.model.fit(self._design(X), y)
        self.n_iter_ = int(self.model.n_iter_)
        return self

    def predict(self, X):
        check_input(X)
        return self.model.predict(self._design(X))


# --------------------------------------------------------------------------- LightGBM
class LightGBM:
    name = "lightgbm"

    def __init__(self, num_boost_round: int = 3000, early_stopping: int = 100, **params):
        self.num_boost_round, self.early_stopping = num_boost_round, early_stopping
        self.params = {"objective": "poisson", "metric": "poisson", "verbosity": -1,
                       "num_threads": 4, **params}

    def _prep(self, X):
        X = np.array(X, dtype="float32", copy=True)
        st = X[:, IDX["station"]]
        X[~np.isin(st, self.known_stations), IDX["station"]] = np.nan   # unseen station -> missing
        return X

    def fit(self, X, y, X_val=None, y_val=None, seed: int = 0):
        check_input(X)
        self.known_stations = np.unique(np.asarray(X[:, IDX["station"]]))
        params = {**self.params, "seed": seed, "bagging_seed": seed, "feature_fraction_seed": seed}
        # Training stations are all known, so the (possibly memory-mapped) matrix is passed as is.
        dtrain = lgb.Dataset(X, label=y, feature_name=FEATURES,
                             categorical_feature=["station"], free_raw_data=True)
        callbacks, valid = [lgb.log_evaluation(0)], []
        self.evals = {}
        if X_val is not None:
            dval = lgb.Dataset(self._prep(X_val), label=y_val, reference=dtrain)
            valid = [dtrain, dval]
            callbacks += [lgb.record_evaluation(self.evals)]
            if self.early_stopping:
                callbacks.append(lgb.early_stopping(self.early_stopping, verbose=False))
        self.model = lgb.train(params, dtrain, num_boost_round=self.num_boost_round,
                               valid_sets=valid, valid_names=["train", "val"][:len(valid)],
                               callbacks=callbacks)
        self.best_iteration = self.model.best_iteration or self.model.current_iteration()
        return self

    def predict(self, X):
        check_input(X)
        return self.model.predict(self._prep(X), num_iteration=self.best_iteration)


# --------------------------------------------------------------------------- Neural network
class _Net(torch.nn.Module):
    def __init__(self, n_stations, n_num, emb, hidden, layers, dropout):
        super().__init__()
        self.st = torch.nn.Embedding(n_stations + 1, emb)    # index 0 = unknown station
        self.hr = torch.nn.Embedding(24 * 2, 6)               # hour x weekend
        self.dw = torch.nn.Embedding(7, 3)
        dims = [emb + 6 + 3 + n_num] + [hidden] * layers
        blocks = []
        for a, b in zip(dims[:-1], dims[1:]):
            blocks += [torch.nn.Linear(a, b), torch.nn.ReLU(), torch.nn.Dropout(dropout)]
        self.mlp = torch.nn.Sequential(*blocks, torch.nn.Linear(dims[-1], 1))

    def forward(self, st, hw, dw, num):
        z = torch.cat([self.st(st), self.hr(hw), self.dw(dw), num], dim=1)
        return self.mlp(z).squeeze(1)   # log of expected pickups


class NeuralNet:
    name = "neural_net"

    def __init__(self, emb=16, hidden=128, layers=2, dropout=0.1, lr=2e-3, weight_decay=0.0,
                 batch=4096, max_epochs=12, patience=2, mask_prob=0.05, fixed_epochs=None,
                 chunk=500_000, **_):
        self.h = dict(emb=emb, hidden=hidden, layers=layers, dropout=dropout)
        self.lr, self.wd, self.batch = lr, weight_decay, batch
        self.max_epochs, self.patience, self.mask_prob = max_epochs, patience, mask_prob
        self.fixed_epochs, self.chunk = fixed_epochs, chunk

    def _tensors(self, X):
        st = station_lookup(self.st_vocab, X[:, IDX["station"]], unknown=0)
        hw = (X[:, IDX["hour"]] + 24 * X[:, IDX["weekend"]]).astype("int64")
        dw = X[:, IDX["dow"]].astype("int64")
        num = self.prep.transform(X)
        return (torch.from_numpy(st), torch.from_numpy(hw), torch.from_numpy(dw),
                torch.from_numpy(num))

    def _loss_on(self, X, y, bs=65536):
        self.net.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for lo in range(0, len(X), 500_000):
                st, hw, dw, num = self._tensors(np.asarray(X[lo:lo + 500_000]))
                yy = torch.from_numpy(np.asarray(y[lo:lo + 500_000], dtype="float32"))
                for b in range(0, len(yy), bs):
                    out = self.net(st[b:b + bs], hw[b:b + bs], dw[b:b + bs], num[b:b + bs])
                    tot += torch.nn.functional.poisson_nll_loss(out, yy[b:b + bs], log_input=True,
                                                                reduction="sum").item()
                    n += len(out)
        return tot / n

    def fit(self, X, y, X_val=None, y_val=None, seed: int = 0, prep_sample=None):
        """X may be a memory-mapped array: training reads it in random chunks of contiguous rows."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        torch.set_num_threads(4)
        idx_s = rng.choice(len(X), size=min(len(X), 1_000_000), replace=False)
        idx_s.sort()
        Xs = np.asarray(X[idx_s])
        check_input(Xs)
        self.st_vocab = {int(s): i + 1 for i, s in
                         enumerate(np.unique(np.asarray(X[:, IDX["station"]])))}
        self.prep = NumericPrep().fit(Xs)
        del Xs
        n_num = len(NUMERIC) + len(MISSING_FLAG_FEATS)
        self.net = _Net(len(self.st_vocab), n_num, **self.h)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        self.history = {"train": [], "val": []}
        best, best_state, bad = np.inf, None, 0
        epochs = self.fixed_epochs or self.max_epochs
        starts = np.arange(0, len(X), self.chunk)
        for ep in range(epochs):
            self.net.train()
            t0, tot, n = time.time(), 0.0, 0
            for lo in rng.permutation(starts):
                Xc = np.asarray(X[lo:lo + self.chunk])
                yc = torch.from_numpy(np.asarray(y[lo:lo + self.chunk], dtype="float32"))
                st, hw, dw, num = self._tensors(Xc)
                mask = torch.from_numpy(rng.random(len(st)) < self.mask_prob)
                st = torch.where(mask, torch.zeros_like(st), st)   # learn the "unknown" embedding
                perm = torch.from_numpy(rng.permutation(len(st)))
                for b in range(0, len(st), self.batch):
                    i = perm[b:b + self.batch]
                    out = self.net(st[i], hw[i], dw[i], num[i])
                    loss = torch.nn.functional.poisson_nll_loss(out, yc[i], log_input=True)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    tot += loss.item() * len(i)
                    n += len(i)
            self.history["train"].append(tot / n)
            if X_val is not None:
                vl = self._loss_on(X_val, y_val)
                self.history["val"].append(vl)
                print(f"    epoch {ep + 1}: train {tot / n:.4f} val {vl:.4f} ({time.time() - t0:.0f}s)",
                      flush=True)
                if self.fixed_epochs is None:
                    if vl < best - 1e-5:
                        best, bad = vl, 0
                        best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
                    else:
                        bad += 1
                        if bad >= self.patience:
                            break
            else:
                print(f"    epoch {ep + 1}: train {tot / n:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.best_epoch = (int(np.argmin(self.history["val"])) + 1
                           if self.history["val"] and self.fixed_epochs is None else epochs)
        return self

    def predict(self, X):
        self.net.eval()
        out = []
        with torch.no_grad():
            for lo in range(0, len(X), 500_000):
                Xc = np.asarray(X[lo:lo + 500_000])
                check_input(Xc)
                st, hw, dw, num = self._tensors(Xc)
                out.append(torch.exp(self.net(st, hw, dw, num)).numpy())
        return np.concatenate(out)


MODELS = {"poisson_glm": PoissonGLM, "lightgbm": LightGBM, "neural_net": NeuralNet}
