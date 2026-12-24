from pathlib import Path
import os, sys, json, time, hashlib, platform, warnings
import numpy as np
import pandas as pd
import joblib
import sklearn, xgboost
from sklearn.model_selection import KFold, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import KNNImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
from IPython.display import display

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/09_validation"
MODELS = OUT / "models"
OUT.mkdir(exist_ok=True, parents=True)
MODELS.mkdir(exist_ok=True)
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
XCOL = ["C", "H", "O", "N", "S", "Mois", "Ash", "VM", "FC", "Temp", "ER", "S/B", "Time", "P", "Size"]
MAIN = {"LHV": "KNN", "H2": "KNN", "CO": "XGBoost", "CO2": "XGBoost", "CH4": "XGBoost"}
data = pd.read_pickle(ROOT / "work/analysis_cohort.pkl").reset_index(drop=True)
params = {
    (r["target"], r["model"]): r["params"]
    for r in json.loads((ROOT / "config/hyperparameters.json").read_text())
}
started = time.perf_counter()


def save(frame, name):
    frame.to_csv(OUT / name, index=False, encoding="utf-8-sig", float_format="%.17g")


def write_json(obj, name):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


write_json(
    {
        "python": sys.version,
        "platform": platform.platform(),
        "sklearn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    },
    "environment.json",
)
# Use the curated publication aliases supplied with approved data.
# The original normalization decisions are separate from the public source code.
alias_path = ROOT / "data/reference_map.csv"
if not alias_path.is_file():
    raise FileNotFoundError("See README.md for access to data/reference_map.csv.")
aliases = pd.read_csv(alias_path, dtype=str, keep_default_na=False).set_index("Reference")
if not aliases.index.is_unique:
    raise ValueError("The publication map must contain one entry per raw label.")
data["Source_reference"] = data.Reference.map(aliases.Source_reference)
data["Grouping_basis"] = (
    data.Reference.map(aliases.Grouping_basis)
    if "Grouping_basis" in aliases
    else "Curated publication label"
)
assert data.Source_reference.notna().all() and data.Source_reference.nunique() == 40
identifiers = {ref: f"S{i + 1:02d}" for i, ref in enumerate(sorted(data.Source_reference.unique()))}
data["Source_group"] = data.Source_reference.map(identifiers)
mapping = (
    data.groupby(["Reference", "Source_group", "Source_reference", "Grouping_basis"], sort=False)
    .size()
    .reset_index(name="N")
)
save(mapping, "reference_map.csv")
save(data[["row_id", "Reference", "Source_group", "Source_reference", "Grouping_basis"]], "groups.csv")
save(
    data.groupby(["Source_group", "Source_reference"], sort=True).size().reset_index(name="N"),
    "group_sizes.csv",
)
assert len(data) == 653 and data.row_id.is_unique and data.Source_group.notna().all()
print(
    "原标签数",
    data.Reference.str.strip().nunique(),
    "统一来源组数",
    data.Source_group.nunique(),
    "记录数",
    len(data),
)
display(mapping)


schemes = {
    "RandomKFold": list(KFold(n_splits=5, shuffle=True, random_state=42).split(data)),
    "GroupKFold": list(GroupKFold(n_splits=5).split(data, groups=data.Source_group)),
}
foldrows = []
assignments = []
for scheme, splits in schemes.items():
    for fold, (train, valid) in enumerate(splits, 1):
        tg = set(data.Source_group.iloc[train])
        vg = set(data.Source_group.iloc[valid])
        if scheme == "GroupKFold":
            assert not tg.intersection(vg)
        foldrows.append(
            dict(
                Scheme=scheme,
                Fold=fold,
                Train_N=len(train),
                Validation_N=len(valid),
                Train_groups=len(tg),
                Validation_groups=len(vg),
                Shared_groups=len(tg & vg),
            )
        )
        for label, indices in [("train", train), ("validation", valid)]:
            assignments.extend(
                dict(
                    Scheme=scheme,
                    Fold=fold,
                    Partition=label,
                    row_id=int(data.row_id.iloc[i]),
                    Source_group=data.Source_group.iloc[i],
                )
                for i in indices
            )
foldsizes = pd.DataFrame(foldrows)
save(foldsizes, "fold_sizes.csv")
save(pd.DataFrame(assignments), "partitions.csv")
write_json(
    {
        "models": MAIN,
        "N": 653,
        "source_groups": int(data.Source_group.nunique()),
        "n_splits": 5,
        "random_kfold_seed": 42,
        "group_kfold_shuffle": False,
        "model_seed": 42,
        "imputer": {
            "n_neighbors": 5,
            "weights": "uniform",
            "metric": "nan_euclidean",
            "fit_scope": "training fold only",
        },
        "preprocess_order": ["KNNImputer", "MinMaxScaler"],
        "retuning": False,
        "selected_parameters": {y: params[(y, m)] for y, m in MAIN.items()},
    },
    "validation.json",
)
display(foldsizes)


def build_model(target):
    family = MAIN[target]
    p = dict(params[(target, family)])
    p["n_jobs"] = 2
    if family == "XGBoost":
        p["random_state"] = 42
    est = KNeighborsRegressor(**p) if family == "KNN" else XGBRegressor(**p)
    return Pipeline(
        [
            ("impute", KNNImputer(n_neighbors=5, weights="uniform", keep_empty_features=True)),
            ("scale", MinMaxScaler()),
            ("model", est),
        ]
    )


def measures(observed, prediction):
    observed = np.asarray(observed)
    prediction = np.asarray(prediction)
    nz = np.abs(observed) > 0
    return dict(
        R2=r2_score(observed, prediction),
        RMSE=float(np.sqrt(mean_squared_error(observed, prediction))),
        MAE=mean_absolute_error(observed, prediction),
        MAPE_nonzero_pct=float(np.mean(np.abs((observed[nz] - prediction[nz]) / observed[nz])) * 100)
        if nz.any()
        else np.nan,
        MAPE_excluded_zeros=int((~nz).sum()),
        N=len(observed),
    )


metrics = []
predictions = []
warning_records = []
fit_time = 0.0


def evaluate_target(target):
    global fit_time
    for scheme, splits in schemes.items():
        for fold, (train, valid) in enumerate(splits, 1):
            folder = MODELS / scheme / target
            folder.mkdir(parents=True, exist_ok=True)
            tick = time.perf_counter()
            model = build_model(target)
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                model.fit(data.iloc[train][XCOL], data.iloc[train][target])
                pred = model.predict(data.iloc[valid][XCOL])
            seconds = time.perf_counter() - tick
            fit_time += seconds
            warning_records.extend(
                dict(
                    Target=target,
                    Scheme=scheme,
                    Fold=fold,
                    Category=w.category.__name__,
                    Message=str(w.message),
                )
                for w in captured
            )
            row = dict(
                Target=target,
                Model=MAIN[target],
                Scheme=scheme,
                Fold=fold,
                Train_N=len(train),
                Seconds=seconds,
                **measures(data.iloc[valid][target], pred),
            )
            metrics.append(row)
            q = data.iloc[valid][["row_id", "Source_group", "Source_reference"]].copy()
            q["Target"] = target
            q["Model"] = MAIN[target]
            q["Scheme"] = scheme
            q["Fold"] = fold
            q["Observed"] = data.iloc[valid][target].to_numpy()
            q["Prediction"] = pred
            q["Residual"] = q.Prediction - q.Observed
            predictions.append(q)
            joblib.dump(model, folder / f"fold_{fold}.joblib", compress=3)
            q.to_csv(
                folder / f"fold_{fold}_predictions.csv",
                index=False,
                encoding="utf-8-sig",
                float_format="%.17g",
            )
            # Export the fold-specific imputed values, retaining original row IDs.
            for partition, ix in [("train", train), ("validation", valid)]:
                imputed = pd.DataFrame(
                    model.named_steps["impute"].transform(data.iloc[ix][XCOL]), columns=XCOL
                )
                imputed.insert(0, "row_id", data.row_id.iloc[ix].to_numpy())
                imputed.to_csv(
                    folder / f"fold_{fold}_{partition}_imputed.csv",
                    index=False,
                    encoding="utf-8-sig",
                    float_format="%.17g",
                )
            save(pd.DataFrame(metrics), "fold_metrics.csv")
            save(pd.concat(predictions, ignore_index=True), "oof_predictions.csv")
            write_json(warning_records, "warnings.json")
            print(
                f"{target} {scheme} fold {fold}: R2={row['R2']:.6f}, RMSE={row['RMSE']:.6f}, {seconds:.3f}s",
                flush=True,
            )
    display(pd.DataFrame(metrics).query("Target==@target"))


evaluate_target("LHV")

evaluate_target("H2")

evaluate_target("CO")

evaluate_target("CO2")

evaluate_target("CH4")

fold_metrics = pd.DataFrame(metrics)
oof = pd.concat(predictions, ignore_index=True)
assert len(fold_metrics) == 50 and len(oof) == 653 * 5 * 2
assert not oof.duplicated(["Scheme", "Target", "row_id"]).any()
assert np.isfinite(oof.Prediction).all()
pooled = []
for (target, model, scheme), g in oof.groupby(["Target", "Model", "Scheme"], sort=False):
    pooled.append(dict(Target=target, Model=model, Scheme=scheme, **measures(g.Observed, g.Prediction)))
pooled = pd.DataFrame(pooled)
fold_summary = (
    fold_metrics.groupby(["Target", "Model", "Scheme"], sort=False)
    .agg(
        R2_mean=("R2", "mean"),
        R2_std=("R2", "std"),
        RMSE_mean=("RMSE", "mean"),
        RMSE_std=("RMSE", "std"),
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
    )
    .reset_index()
)
random = pooled[pooled.Scheme.eq("RandomKFold")].drop(columns="Scheme")
grouped = pooled[pooled.Scheme.eq("GroupKFold")].drop(columns="Scheme")
comparison = random.merge(grouped, on=["Target", "Model"], suffixes=("_Random", "_Group"))
comparison["R2_change"] = comparison.R2_Group - comparison.R2_Random
comparison["RMSE_change"] = comparison.RMSE_Group - comparison.RMSE_Random
comparison["RMSE_increase_pct"] = 100 * (comparison.RMSE_Group / comparison.RMSE_Random - 1)
old = pd.read_csv(ROOT / "results/01_prediction/metrics.csv")
old = old[old.Split.eq("test") & old.apply(lambda r: r.Model == MAIN[r.Target], axis=1)][
    ["Target", "Model", "R2", "RMSE", "MAE", "N"]
]
old = old.rename(columns={c: c + "_Original_test" for c in ["R2", "RMSE", "MAE", "N"]})
comparison = comparison.merge(old, on=["Target", "Model"])
by_source = []
for (target, model, scheme, source, reference), g in oof.groupby(
    ["Target", "Model", "Scheme", "Source_group", "Source_reference"], sort=False
):
    by_source.append(
        dict(
            Target=target,
            Model=model,
            Scheme=scheme,
            Source_group=source,
            Reference=reference,
            N=len(g),
            RMSE=float(np.sqrt(mean_squared_error(g.Observed, g.Prediction))),
            MAE=mean_absolute_error(g.Observed, g.Prediction),
            SSE=float(np.square(g.Prediction - g.Observed).sum()),
        )
    )
by_source = pd.DataFrame(by_source)
for frame, name in [
    (pooled, "pooled.csv"),
    (fold_summary, "fold_summary.csv"),
    (comparison, "comparison.csv"),
    (by_source, "by_source.csv"),
]:
    save(frame, name)
with pd.ExcelWriter(OUT / "validation.xlsx") as writer:
    for name, frame in [
        ("Comparison", comparison),
        ("Pooled_OOF", pooled),
        ("Fold_mean_SD", fold_summary),
        ("Fold_metrics", fold_metrics),
        ("OOF_predictions", oof),
        ("Source_errors", by_source),
        ("Source_mapping", mapping),
        ("Fold_sizes", foldsizes),
    ]:
        frame.to_excel(writer, sheet_name=name, index=False)
write_json(
    {
        "completed_fits": len(fold_metrics),
        "fit_predict_seconds": fit_time,
        "notebook_seconds": time.perf_counter() - started,
        "records": len(data),
        "source_groups": data.Source_group.nunique(),
        "group_overlap_each_fold": 0,
        "original_models_modified": False,
        "retuned": False,
    },
    "complete.json",
)
display(comparison)
display(fold_summary)
print("拟合与预测累计秒数", fit_time, "Notebook运行秒数", time.perf_counter() - started)
