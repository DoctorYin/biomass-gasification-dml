"""共同配置、同一拟合，同时输出 ATE / CATE / DML 反事实。

各关系分别保存拟合对象、重采样数组及效应结果。
"""

from pathlib import Path
import ast
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import KNNImputer
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from econml.dml import LinearDML, CausalForestDML, NonParamDML
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["LDML", "CFDML", "NPDML"]
TREATMENTS = ["Temp", "ER", "S/B"]
OUTCOMES = ["LHV", "H2", "CO", "CO2", "CH4"]
BASE = ["C", "H", "N", "S", "O", "Ash", "Mois", "VM", "FC", "Size", "Time", "P"]
MAIN = {"LHV": "KNN", "H2": "KNN", "CO": "XGBoost", "CO2": "XGBoost", "CH4": "XGBoost"}
UNITS = {
    "Temp": "°C",
    "ER": "dimensionless",
    "S/B": "kg/kg",
    "LHV": "MJ/kg",
    "H2": "percentage points",
    "CO": "percentage points",
    "CO2": "percentage points",
    "CH4": "percentage points",
}
GRID = {
    "Temp": np.arange(650.0, 1051.0, 50.0),
    "ER": np.round(np.arange(0.10, 0.401, 0.02), 2),
    "S/B": np.r_[np.round(np.arange(0.0, 2.5, 0.2), 2), 2.5],
}
N_BOOT = 100
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
threadpool_limits(limits=1)


def safe(value):
    return str(value).replace("/", "_")


def log(message):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str))
    tmp.replace(path)


def save_table(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.17g")


def load_context():
    config = json.loads((ROOT / "config/dml.json").read_text())
    data = pd.read_pickle(ROOT / "work/completed_analysis_data.pkl")
    params = {
        (r["target"], r["model"]): r["params"]
        for r in json.loads((ROOT / "config/hyperparameters.json").read_text())
    }
    # Recreate the reference scale locally, keeping the three sample SDs out of the release.
    increments = {t: float(data[t].std(ddof=0)) for t in TREATMENTS}
    for row in config["relations"]:
        row["Effect_increment"] = increments[row["Treatment"]]
    return config, data, params


def nuisance(y, params):
    name = MAIN[y]
    p = dict(params[(y, name)])
    if name == "MLP":
        p["hidden_layer_sizes"] = tuple(p["hidden_layer_sizes"])
    if name != "KNN":
        p["random_state"] = 42
    if name in ["KNN", "LightGBM", "XGBoost"]:
        p["n_jobs"] = 1
    if name == "LightGBM":
        p["verbosity"] = -1
    cls = {
        "KNN": KNeighborsRegressor,
        "GBM": GradientBoostingRegressor,
        "LightGBM": LGBMRegressor,
        "MLP": MLPRegressor,
        "XGBoost": XGBRegressor,
    }[name]
    return Pipeline(
        [
            ("impute", KNNImputer(n_neighbors=5, weights="uniform", keep_empty_features=True)),
            ("scale", MinMaxScaler()),
            ("model", cls(**p)),
        ]
    )


def make_cv(ids):
    ids = np.asarray(ids)
    unique = np.unique(ids)
    return [
        (np.flatnonzero(np.isin(ids, unique[a])), np.flatnonzero(np.isin(ids, unique[b])))
        for a, b in KFold(2, shuffle=True, random_state=42).split(unique)
    ]


def fit_model(data, relation, family, params):
    y, t = relation["Outcome"], relation["Treatment"]
    args = dict(
        model_y=nuisance(y, params),
        model_t=nuisance(y, params),
        cv=make_cv(data.row_id),
        random_state=42,
        allow_missing=True,
    )
    if family == "LDML":
        model = LinearDML(**args)
    elif family == "CFDML":
        model = CausalForestDML(**args, n_estimators=300, min_samples_leaf=15, n_jobs=1)
    else:
        model = NonParamDML(
            **args,
            model_final=RandomForestRegressor(
                n_estimators=150, max_depth=8, min_samples_leaf=10, random_state=42, n_jobs=1
            ),
        )
    model.fit(
        data[y].to_numpy(float),
        data[t].to_numpy(float),
        X=data[[relation["Moderator_X"]]].to_numpy(float),
        W=data[relation["W"]].to_numpy(float),
        cache_values=True,
        inference=None,
    )
    return model


def evaluate(model, data, r, xgrid, tgrid):
    """同一模型的全部输出；ATE在实际样本上平均，不对均匀网格平均。"""
    x = data[[r["Moderator_X"]]].to_numpy(float)
    unit = np.asarray(model.const_marginal_effect(x)).reshape(-1)
    curve_unit = np.asarray(model.const_marginal_effect(xgrid[:, None])).reshape(-1)
    effects = np.column_stack(
        [
            np.asarray(model.effect(x, T0=data[r["Treatment"]].to_numpy(float), T1=float(v))).reshape(-1)
            for v in tgrid
        ]
    )
    cf = data[r["Outcome"]].to_numpy(float)[:, None] + effects
    if not all(np.isfinite(a).all() for a in [unit, curve_unit, cf]):
        raise FloatingPointError("模型产生非有限数值，已停止本组合；不替换或裁剪计算结果")
    return unit, curve_unit, cf, effects


def run_relation(t, y):
    config, data, params = load_context()
    r = next(x for x in config["relations"] if x["Treatment"] == t and x["Outcome"] == y)
    pair = ROOT / "results/03_DML" / f"{safe(t)}_{y}"
    pair.mkdir(parents=True, exist_ok=True)
    config_hash = digest(ROOT / "config/dml.json")
    old = pair / "relation.json"
    if old.exists() and json.loads(old.read_text())["config_sha256"] != config_hash:
        raise RuntimeError("共同配置已改变，不能复用旧检查点")
    write_json({**r, "config_sha256": config_hash}, old)
    save_table(data[["row_id", t, y] + r["Adjustment_all"]], pair / "analysis_cohort.csv")
    xgrid = np.linspace(data[r["Moderator_X"]].min(), data[r["Moderator_X"]].max(), 100)
    tgrid = GRID[t][(GRID[t] >= data[t].min()) & (GRID[t] <= data[t].max())]
    sd = r["Effect_increment"]
    for family in MODELS:
        folder = pair / family
        folder.mkdir(exist_ok=True)
        if (folder / "complete.json").exists():
            log(f"本轮检查点已完成：{t}→{y} {family}")
            continue
        start = time.perf_counter()

        def record_warning(message, category, filename, lineno, file=None, line=None):
            with (folder / "warnings.log").open("a") as f:
                f.write(f"{category.__name__}: {message} [{filename}:{lineno}]\n")

        warnings.showwarning = record_warning
        warnings.simplefilter("always")
        log(f"开始 {t}→{y} {family}；100次Bootstrap；调整变量{len(r['Adjustment_all'])}项")
        mp = folder / "fitted_model.joblib"
        if mp.exists():
            model = joblib.load(mp)
        else:
            model = fit_model(data, r, family, params)
            joblib.dump(model, mp, compress=3)
        unit, curve_unit, cf, effects = evaluate(model, data, r, xgrid, tgrid)
        save_table(
            pd.DataFrame(
                {
                    "row_id": data.row_id,
                    "Moderator_value": data[r["Moderator_X"]],
                    "Effect_per_raw_unit": unit,
                    "Effect_per_reference_SD": unit * sd,
                }
            ),
            folder / "individual_effects.csv",
        )
        np.savez_compressed(
            folder / "counterfactual_individual.npz",
            row_id=data.row_id,
            interventions=tgrid,
            effects=effects,
            counterfactual=cf,
        )
        yr, tr, _, _ = model.residuals_
        np.savez_compressed(
            folder / "first_stage_residuals.npz", row_id=data.row_id, Y_residual=yr, T_residual=tr
        )
        bdir = folder / "bootstrap"
        bdir.mkdir(exist_ok=True)
        for b in range(N_BOOT):
            path = bdir / f"{b:03}.npz"
            if path.exists():
                continue
            rng = np.random.default_rng(42000 + b)
            draw = data.iloc[rng.integers(0, len(data), len(data))].copy().reset_index(drop=True)
            try:
                fitted = fit_model(draw, r, family, params)
                uu, cc, yy, ee = evaluate(fitted, data, r, xgrid, tgrid)
                ry, rt, _, _ = fitted.residuals_
                np.savez_compressed(
                    path,
                    iteration=b,
                    sample_row_ids=draw.row_id,
                    unit_effect=uu,
                    curve_unit=cc,
                    cf_mean=yy.mean(axis=0),
                    Y_residual=ry,
                    T_residual=rt,
                )
            except Exception as e:
                write_json({"iteration": b, "error": repr(e)}, folder / "failure.json")
                raise
            if (b + 1) % 10 == 0:
                log(f"{t}→{y} {family} Bootstrap {b + 1}/100")
        boots = [dict(np.load(bdir / f"{b:03}.npz")) for b in range(N_BOOT)]
        bu = np.vstack([z["unit_effect"] for z in boots])
        ba = bu.mean(axis=1) * sd
        bc = np.vstack([z["curve_unit"] for z in boots]) * sd
        bf = np.vstack([z["cf_mean"] for z in boots])
        meta = {
            "Treatment": t,
            "Outcome": y,
            "Model": family,
            "Moderator": r["Moderator_X"],
            "Selected_final": family == r["Selected_model"],
            "N": len(data),
            "Bootstrap_N": N_BOOT,
            "Increment": sd,
            "Effect_scale": "one fixed reference SD",
            "T_unit": UNITS[t],
            "Y_unit": UNITS[y],
        }
        ate = pd.DataFrame(
            [
                {
                    **meta,
                    "ATE": unit.mean() * sd,
                    "ATE_per_raw_unit": unit.mean(),
                    "Bootstrap_mean": ba.mean(),
                    "Bootstrap_median": np.median(ba),
                    "CI_low": np.quantile(ba, 0.025),
                    "CI_high": np.quantile(ba, 0.975),
                    "Bootstrap_SD": ba.std(ddof=1),
                    "Bootstrap_min": ba.min(),
                    "Bootstrap_max": ba.max(),
                }
            ]
        )
        cate = pd.DataFrame(
            {
                "Moderator_value": xgrid,
                "CATE": curve_unit * sd,
                "CATE_per_raw_unit": curve_unit,
                "CI_low": np.quantile(bc, 0.025, axis=0),
                "CI_high": np.quantile(bc, 0.975, axis=0),
            }
        )
        counter = pd.DataFrame(
            {
                "Intervention": tgrid,
                "Counterfactual_mean": cf.mean(axis=0),
                "Mean_shift": effects.mean(axis=0),
                "CI_low": np.quantile(bf, 0.025, axis=0),
                "CI_high": np.quantile(bf, 0.975, axis=0),
                "Observed_mean": data[y].mean(),
            }
        )
        for frame in [cate, counter]:
            for key, value in meta.items():
                frame[key] = value
        for name, frame in [("ate", ate), ("cate", cate), ("counterfactual", counter)]:
            save_table(frame, folder / f"{name}.csv")
        save_table(
            pd.DataFrame(
                {
                    "Iteration": np.arange(N_BOOT),
                    "ATE": ba,
                    "ATE_per_raw_unit": bu.mean(axis=1),
                    "Near_zero_T_residual_N": [
                        int((np.abs(z["T_residual"]) < 1e-8).sum()) for z in boots
                    ],
                }
            ),
            folder / "bootstrap_ate.csv",
        )
        # 沿用已保存的522/131划分和各自顺序；同一个训练模型在两组条件上评价。
        train = data[data.split == "train"].sort_values("partition_order").copy()
        test = data[data.split == "test"].sort_values("partition_order").copy()
        tm = fit_model(train, r, family, params)
        joblib.dump(tm, folder / "train_only_model.joblib", compress=3)
        atr = float(np.mean(tm.const_marginal_effect(train[[r["Moderator_X"]]].to_numpy(float))) * sd)
        ate_test = float(
            np.mean(tm.const_marginal_effect(test[[r["Moderator_X"]]].to_numpy(float))) * sd
        )
        tt = pd.DataFrame(
            [
                {
                    **meta,
                    "Train_N": len(train),
                    "Test_N": len(test),
                    "Train_ATE": atr,
                    "Test_ATE": ate_test,
                    "Difference_of_magnitudes": abs(abs(atr) - abs(ate_test)),
                    "Abs_signed_difference": abs(atr - ate_test),
                }
            ]
        )
        save_table(tt, folder / "train_test.csv")
        write_json(
            {
                "complete": True,
                "bootstrap_N": N_BOOT,
                "config_sha256": config_hash,
                "seconds": time.perf_counter() - start,
                "selection": "fixed final configuration",
            },
            folder / "complete.json",
        )
        log(f"完成 {t}→{y} {family}；ATE={ate.ATE.iloc[0]:.8g}")
        display(ate)
    log(f"{t}→{y} 三种模型完成。")
