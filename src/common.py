from IPython.display import display
from pathlib import Path
import os, json, re, time, hashlib, warnings, platform, sys
import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results"
FIG = ROOT / "figures"
for p in [RESULT, FIG, ROOT / "work", ROOT / "results/runtime"]:
    p.mkdir(parents=True, exist_ok=True)
SEED = 42
XCOL = ["C", "H", "O", "N", "S", "Mois", "Ash", "VM", "FC", "Temp", "ER", "S/B", "Time", "P", "Size"]
YCOL = ["LHV", "H2", "CO", "CO2", "CH4"]
TS = ["Temp", "ER", "S/B"]
MAIN = {"LHV": "KNN", "H2": "KNN", "CO": "XGBoost", "CO2": "XGBoost", "CH4": "XGBoost"}
PARAMS = {
    (r["target"], r["model"]): r["params"]
    for r in json.loads((ROOT / "config/hyperparameters.json").read_text())
}
UNITS = {
    **{c: "wt.%" for c in XCOL[:9]},
    "Temp": "°C",
    "ER": "dimensionless",
    "S/B": "kg/kg",
    "Time": "min",
    "P": "kPa",
    "Size": "mm",
    **{c: "vol.%" for c in YCOL},
    "LHV": "MJ/kg",
}


def safe(s):
    return str(s).replace("/", "_")


def write_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str))
    tmp.replace(path)


def save_table(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.15g")


def book(path, sheets):
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        for name, frame in sheets.items():
            frame.to_excel(w, sheet_name=name[:31], index=False)


def model_for(y, name, seed=42):
    p = dict(PARAMS[(y, name)])
    if name == "MLP":
        p["hidden_layer_sizes"] = tuple(p["hidden_layer_sizes"])
    classes = {
        "RF": RandomForestRegressor,
        "GBM": GradientBoostingRegressor,
        "AdaBoost": AdaBoostRegressor,
        "SVM": SVR,
        "MLP": MLPRegressor,
        "KNN": KNeighborsRegressor,
        "XGBoost": XGBRegressor,
        "LightGBM": LGBMRegressor,
    }
    if name not in ["SVM", "KNN"]:
        p["random_state"] = seed
    if name in ["RF", "XGBoost", "LightGBM", "KNN"]:
        p["n_jobs"] = 2
    if name == "LightGBM":
        p["verbosity"] = -1
    return classes[name](**p)


def pipeline_for(y, name, seed=42):
    return Pipeline(
        [
            ("impute", KNNImputer(n_neighbors=5, weights="uniform", keep_empty_features=True)),
            ("scale", MinMaxScaler()),
            ("model", model_for(y, name, seed)),
        ]
    )


def measures(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    nonzero = np.abs(y) > 0
    return {
        "R2": r2_score(y, p),
        "RMSE": np.sqrt(mean_squared_error(y, p)),
        "MAE": mean_absolute_error(y, p),
        "MAPE_nonzero_pct": float(np.mean(np.abs((y[nonzero] - p[nonzero]) / y[nonzero])) * 100)
        if nonzero.any()
        else np.nan,
        "MAPE_excluded_zeros": int((~nonzero).sum()),
        "N": len(y),
    }


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


np.random.seed(SEED)
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)


# 所有训练警告保存在results/runtime，不隐藏未收敛信息。
def record_warning(message, category, filename, lineno, file=None, line=None):
    with (ROOT / "results/runtime/warnings.log").open("a") as f:
        f.write(f"{category.__name__}: {message} [{filename}:{lineno}]\n")


warnings.showwarning = record_warning
warnings.simplefilter("always")
