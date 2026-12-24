"""CATE：模型自带区间及100次内置Bootstrap。"""

from pathlib import Path
import json
import time
import gc
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import BaseCrossValidator, KFold
from sklearn.ensemble import RandomForestRegressor
from econml.dml import LinearDML, CausalForestDML, NonParamDML
from econml.inference import BootstrapInference
from IPython.display import display, Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from recompute import ROOT, load_context, nuisance, make_cv, save_table, write_json, digest, log

OUT = ROOT / "results/06_CATE"
LIMIT = 1000.0
BOOT_SEED = 42000


class SourceRowCV(BaseCrossValidator):
    """Preserve original make_cv: split sorted unique source IDs into two folds.

    groups is the original experimental row ID, not the paper/source ID.
    Store the actual rows/folds on each cloned splitter for audit.
    """

    def get_n_splits(self, X=None, y=None, groups=None):
        return 2

    def split(self, X, y=None, groups=None):
        if groups is None:
            raise ValueError("Original row IDs are required")
        ids = np.asarray(groups)
        self.sample_row_ids_ = ids.copy()
        self.folds_ = make_cv(ids)
        for train, test in self.folds_:
            if np.intersect1d(ids[train], ids[test]).size:
                raise ValueError("A source row occurs in both folds")
            yield train, test


# Four panels used the already fitted stage-04 estimators.
SAVED_INTERVALS = {("Temp", "LHV"), ("S/B", "LHV"), ("Temp", "CO2"), ("Temp", "CH4")}


def saved_interval(t, y, data, r, family, folder):
    from scipy.stats import norm

    stage = ROOT / "results/03_DML" / f"{t.replace('/', '_')}_{y}" / family
    model = joblib.load(stage / "fitted_model.joblib")
    sd = float(r["Effect_increment"])
    moderator = r["Moderator_X"]
    x = np.linspace(data[moderator].min(), data[moderator].max(), 100)[:, None]
    new = family
    center = np.asarray(model.const_marginal_effect(x)).reshape(-1) * sd
    xx = model.featurizer_.transform(x) if model.featurizer_ is not None else x
    final = model.model_final_
    lo = np.full(100, np.nan)
    hi = lo.copy()
    if new == "CFDML":
        pred, var = final.predict_and_var(xx)
        assert np.allclose(pred.reshape(-1) * sd, center)
        se = np.sqrt(var.reshape(-1)) * sd
        lo, hi = center - norm.ppf(0.975) * se, center + norm.ppf(0.975) * se
        method = "BLB: covariance from saved forest; no refitting"
    elif new == "LDML":
        assert final.cov_type == "HC0" and not final.fit_intercept
        assert np.allclose(final.predict(xx).reshape(-1) * sd, center)
        n = float(final._n_obs)
        q = len(final._param)
        se = np.asarray(final.prediction_stderr(xx)).reshape(-1) * np.sqrt(n / (n - q)) * sd
        lo, hi = center - norm.ppf(0.975) * se, center + norm.ppf(0.975) * se
        method = "HC1: saved HC0 covariance with n/(n-p) correction; no refitting"
    result = pd.DataFrame(
        {
            "Moderator_value": x[:, 0],
            "Treatment": t,
            "Outcome": y,
            "Model": family,
            "Moderator": moderator,
            "Increment": sd,
            "Effect_scale": "one fixed reference SD",
            "T_unit": r["T_unit"],
            "Y_unit": r["Y_unit"],
            "CATE_full_fit": center,
            "CATE": np.where(np.abs(center) >= LIMIT, np.nan, center),
            "Center_removed_abs1000": np.abs(center) >= LIMIT,
            "CI_low_native": lo,
            "CI_high_native": hi,
            "CI_low": lo,
            "CI_high": hi,
            "Bootstrap_retained_N": np.nan,
            "Bootstrap_removed_N": 0,
            "Method": method,
            "Analytic_bound_exceeds1000": (np.abs(lo) >= LIMIT) | (np.abs(hi) >= LIMIT),
            "Width_current": hi - lo,
            "Zero_in_current": (lo <= 0) & (hi >= 0),
            "Interval_available": np.isfinite(lo) & np.isfinite(hi),
        }
    )
    save_table(result, folder / "CATE.csv")
    write_json(
        {"Treatment": t, "Outcome": y, "Model": family, "Method": method}, folder / "complete.json"
    )
    display(result)


def run_relation(t, y):
    config, data, params = load_context()
    r = next(v for v in config["relations"] if v["Treatment"] == t and v["Outcome"] == y)
    family = r["Selected_model"]
    folder = OUT / f"{t.replace('/', '_')}_{y}_{family}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "complete.json").exists():
        log(f"复用本阶段已完成结果 {t}→{y} {family}")
        return
    if (t, y) in SAVED_INTERVALS:
        return saved_interval(t, y, data, r, family, folder)
    args = dict(
        model_y=nuisance(y, params),
        model_t=nuisance(y, params),
        cv=SourceRowCV(),
        random_state=42,
        allow_missing=True,
    )
    if family == "LDML":
        model = LinearDML(**args)
        inference = "statsmodels"
    elif family == "CFDML":
        model = CausalForestDML(**args, n_estimators=300, min_samples_leaf=15, n_jobs=1)
        inference = "blb"
    else:
        model = NonParamDML(
            **args,
            model_final=RandomForestRegressor(
                n_estimators=150, max_depth=8, min_samples_leaf=10, random_state=42, n_jobs=1
            ),
        )
        inference = BootstrapInference(
            n_bootstrap_samples=100, bootstrap_type="percentile", n_jobs=1, verbose=10
        )
    x = np.linspace(data[r["Moderator_X"]].min(), data[r["Moderator_X"]].max(), 100)[:, None]
    sd = float(r["Effect_increment"])
    log(
        f"开始 {t}→{y} {family}，"
        + ("内置Bootstrap 100次" if family == "NPDML" else f"区间={inference}")
    )
    started = time.time()
    np.random.seed(BOOT_SEED)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        model.fit(
            data[y].to_numpy(float),
            data[t].to_numpy(float),
            X=data[[r["Moderator_X"]]].to_numpy(float),
            W=data[r["W"]].to_numpy(float),
            groups=data.row_id.to_numpy(),
            cache_values=True,
            inference=inference,
        )
        center = np.asarray(model.const_marginal_effect(x)).reshape(-1) * sd
        lo, hi = model.const_marginal_effect_interval(x, alpha=0.05)
        lo = np.asarray(lo).reshape(-1) * sd
        hi = np.asarray(hi).reshape(-1) * sd
    warning_rows = [{"category": v.category.__name__, "message": str(v.message)} for v in captured]
    write_json(warning_rows, folder / "warnings.json")
    if not all(np.isfinite(v).all() for v in [center, lo, hi]):
        raise ValueError(f"Nonfinite estimate or interval: {t} {y}")
    result = pd.DataFrame({"Moderator_value": x[:, 0]})
    for key, value in dict(
        Treatment=t,
        Outcome=y,
        Model=family,
        Moderator=r["Moderator_X"],
        Increment=sd,
        Effect_scale="one fixed reference SD",
        T_unit={"Temp": "°C", "ER": "dimensionless", "S/B": "kg/kg"}[t],
        Y_unit="MJ/kg" if y == "LHV" else "percentage points",
    ).items():
        result[key] = value
    result["CATE_full_fit"] = center
    result["CATE"] = np.where(np.abs(center) >= LIMIT, np.nan, center)
    result["Center_removed_abs1000"] = np.abs(center) >= LIMIT
    result["CI_low_native"] = lo
    result["CI_high_native"] = hi
    result["CI_low"] = lo
    result["CI_high"] = hi
    result["Bootstrap_retained_N"] = np.nan
    result["Bootstrap_removed_N"] = 0
    result["Method"] = "model-based statsmodels" if family == "LDML" else "model-based blb"
    if family == "NPDML":
        # Public inference result exposes the native percentile replicate distribution.
        raw = np.asarray(model.const_marginal_effect_inference(x).pred_dist).reshape(100, 100) * sd
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite bootstrap effect; no silent removal")
        assert np.allclose(np.quantile(raw, 0.025, axis=0), lo) and np.allclose(
            np.quantile(raw, 0.975, axis=0), hi
        )
        mask = np.abs(raw) >= LIMIT
        kept = np.where(mask, np.nan, raw)
        filtered_lo = np.full(100, np.nan)
        filtered_hi = np.full(100, np.nan)
        for i in range(100):
            vals = raw[:, i][~mask[:, i]]
            if len(vals):
                filtered_lo[i], filtered_hi[i] = np.quantile(vals, [0.025, 0.975])
        result["CI_low"] = filtered_lo
        result["CI_high"] = filtered_hi
        result["Bootstrap_retained_N"] = (~mask).sum(axis=0)
        result["Bootstrap_removed_N"] = mask.sum(axis=0)
        result["Method"] = "native percentile bootstrap; pointwise abs1000 exclusion"
        # Internal fitted clones are read only for row/fold and model checkpoint export.
        clones = model._inference._est._instances
        sample_ids = np.vstack([m.cv.sample_row_ids_ for m in clones])
        fold_ids = np.full(sample_ids.shape, -1, dtype=int)
        for b, m in enumerate(clones):
            for k, (_, test) in enumerate(m.cv.folds_):
                fold_ids[b, test] = k
            assert np.array_equal(sample_ids[b].shape, np.array([653]))
            assert not np.intersect1d(
                sample_ids[b][fold_ids[b] == 0], sample_ids[b][fold_ids[b] == 1]
            ).size
        np.savez_compressed(
            folder / "bootstrap_replicates.npz",
            raw_CATE=raw,
            retained_CATE=kept,
            removed_mask=mask,
            sample_row_ids=sample_ids,
            crossfit_fold=fold_ids,
            Moderator_value=x[:, 0],
            CATE_full_fit=center,
            CI_low_native=lo,
            CI_high_native=hi,
        )
        long = pd.DataFrame(
            {
                "Iteration": np.repeat(np.arange(100), 100),
                "Grid_index": np.tile(np.arange(100), 100),
                "Moderator_value": np.tile(x[:, 0], 100),
                "CATE": raw.reshape(-1),
                "Removed": mask.reshape(-1),
            }
        )
        save_table(long, folder / "bootstrap_values.csv")
        save_table(long.loc[long.Removed], folder / "excluded_values.csv")
    result["Analytic_bound_exceeds1000"] = (family != "NPDML") & (
        (np.abs(lo) >= LIMIT) | (np.abs(hi) >= LIMIT)
    )
    result["Width_current"] = result.CI_high - result.CI_low
    result["Zero_in_current"] = (result.CI_low <= 0) & (result.CI_high >= 0)
    result["Interval_available"] = result.CI_low.notna() & result.CI_high.notna()
    save_table(result, folder / "CATE.csv")
    # Complete model includes the 100 fitted clones for NPDML.
    joblib.dump(model, folder / "fitted_model_with_inference.joblib", compress=3)
    record = dict(
        Treatment=t,
        Outcome=y,
        Model=family,
        Seconds=time.time() - started,
        Removed_point_values=int(result.Bootstrap_removed_N.sum()),
        Analytic_bound_exceeds1000_N=int(result.Analytic_bound_exceeds1000.sum()),
        Warnings=len(warning_rows),
    )
    write_json(record, folder / "complete.json")
    display(result)
    log(
        f"完成 {t}→{y} {family}；用时{record['Seconds']:.1f}s；删除{record['Removed_point_values']}个重采样点值"
    )
    del model
    gc.collect()


def aggregate():
    config, _, _ = load_context()
    frames = []
    for r in config["relations"]:
        folder = OUT / f"{r['Treatment'].replace('/', '_')}_{r['Outcome']}_{r['Selected_model']}"
        frames.append(pd.read_csv(folder / "CATE.csv"))
    combined = pd.concat(frames, ignore_index=True)
    save_table(combined, OUT / "cate_curves.csv")
    display(combined)
