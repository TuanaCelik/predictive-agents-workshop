"""The two things the agent can do with the data.

- ``ChurnModel``: the handoff to TabPFN. Fits once on the history split via the
  Prior Labs API and scores whatever rows it's given. The agent never trains
  a model itself.
- ``run_lookup``: runs a short pandas snippet written by the LLM against the
  history data, for questions that are facts about the data as it is.
"""

from __future__ import annotations

import csv
import io
import os
import time
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

from .data import ID, TARGET, load_current, load_history, split_xy, strip_quotes

# TabPFN-4 on the Prior Labs API. TABPFN_MODEL=v3.5_default (or auto) to compare.
TABPFN_MODEL = os.environ.get("TABPFN_MODEL", "v4_default")


class ChurnModel:
    """A TabPFN classifier fit on the telco history split, lazily and once.

    Pass ``model=`` a TabPFNClassifier you already fit on the history split (as
    notebook 03 does) and the tools use it as-is, with no second fit.
    """

    def __init__(self, model=None) -> None:
        self._model = None
        self.feature_columns: list[str] | None = None
        self.classes_: list[str] | None = None
        self.fit_seconds: float | None = None
        if model is not None:
            self._model = model
            self.feature_columns = list(split_xy(load_history())[0].columns)
            self.classes_ = [str(c) for c in model.classes_]

    def fit(self) -> "ChurnModel":
        from tabpfn_client import TabPFNClassifier

        X, y = split_xy(load_history())
        self.feature_columns = list(X.columns)
        t0 = time.perf_counter()
        model = TabPFNClassifier(model_path=TABPFN_MODEL)
        model.fit(X, y)  # only keep it once the fit succeeded, so a failed call can be retried
        self._model = model
        self.fit_seconds = time.perf_counter() - t0
        self.classes_ = [str(c) for c in model.classes_]
        return self

    @property
    def is_fit(self) -> bool:
        return self._model is not None

    def _align(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Make pasted rows look like the training features."""
        assert self.feature_columns is not None
        rows = strip_quotes(rows.copy())
        rows = rows.drop(columns=[c for c in (TARGET, ID) if c in rows.columns])  # never features
        if "TotalCharges" in rows.columns:
            rows["TotalCharges"] = pd.to_numeric(rows["TotalCharges"], errors="coerce")
        missing = [c for c in self.feature_columns if c not in rows.columns]
        for c in missing:
            rows[c] = np.nan  # TabPFN handles missing values natively
        return rows[self.feature_columns]

    def predict_proba(self, rows: pd.DataFrame) -> pd.Series:
        """Probability of churn (class 'Yes') for each row."""
        if not self.is_fit:
            self.fit()
        assert self._model is not None and self.classes_ is not None
        X = self._align(rows)
        proba = self._model.predict_proba(X)
        yes = self.classes_.index("Yes")
        return pd.Series(proba[:, yes], index=rows.index, name="p_churn")

    # --- the two tool-shaped entry points the LLM gets to call -------------

    def score_current_customers(self, top_n: int = 10) -> dict:
        """Score every current (unlabeled) customer; return the riskiest."""
        current = load_current()
        t0 = time.perf_counter()
        p = self.predict_proba(current)
        secs = time.perf_counter() - t0
        out = current.assign(p_churn=p.round(3)).sort_values("p_churn", ascending=False)
        cols = ["tenure", "Contract", "InternetService", "PaymentMethod", "MonthlyCharges", "p_churn"]
        return {
            "n_scored": int(len(out)),
            "share_above_50pct": round(float((p > 0.5).mean()), 3),
            "top_customers": out[cols].head(top_n).reset_index().to_dict("records"),  # keyed by customerID
            "seconds": round(secs, 1),
            "note": "p_churn is TabPFN's calibrated probability that the customer churns. Base rate in history is 26.5%.",
        }

    def score_rows(self, rows_csv: str) -> dict:
        """Score rows pasted as CSV (with or without a header, with or without a customerID)."""
        from .data import DATA_DIR

        header = list(pd.read_csv(DATA_DIR / "telco_churn_current.csv", nrows=0).columns)
        first = rows_csv.strip().splitlines()[0]
        has_header = first.split(",")[0].strip().strip("'\"") in header
        if not has_header:  # a bare row may or may not start with its customerID
            n_fields = len(next(csv.reader([first], quotechar="'")))
            names = header if n_fields == len(header) else [c for c in header if c != ID]
        rows = pd.read_csv(
            io.StringIO(rows_csv.strip()),
            header=0 if has_header else None,
            names=None if has_header else names,
            quotechar="'",  # the dataset quotes multi-word values with single quotes
        )
        key = ID if ID in rows.columns else "row"
        if key == ID:
            rows = rows.set_index(ID)
        p = self.predict_proba(rows)
        return {
            "predictions": [
                {key: i if key == ID else int(i), "p_churn": round(float(v), 3), "label": "Yes" if v >= 0.5 else "No"}
                for i, v in p.items()
            ],
            "note": "p_churn is TabPFN's probability of churn; label uses a 0.5 cut-off.",
        }


def run_lookup(code: str) -> str:
    """Run a pandas snippet against the history data and return what it prints.

    The snippet sees a DataFrame called ``df`` (the labeled history split) and
    ``pd``. This is a workshop convenience — in a real app you'd sandbox it.
    """
    df = load_history()
    buf = io.StringIO()
    local: dict = {"df": df, "pd": pd, "np": np}
    try:
        with redirect_stdout(buf):
            exec(code, local)  # noqa: S102 - workshop demo, trusted LLM output
    except Exception as e:  # surface errors to the LLM so it can retry
        return f"ERROR: {type(e).__name__}: {e}"
    out = buf.getvalue().strip()
    return out[:4000] if out else "(the code printed nothing — use print())"
