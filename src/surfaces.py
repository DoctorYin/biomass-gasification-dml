"""Evaluate two-input prediction responses using the existing fitted pipelines."""

from pathlib import Path
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "2"
import json, hashlib, time, sys
import numpy as np
import pandas as pd
import joblib, sklearn
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT
OUT = ROOT / "results/11_surfaces"
QA = OUT / "checks"
QA.mkdir(exist_ok=True, parents=True)
XCOL = ["C", "H", "O", "N", "S", "Mois", "Ash", "VM", "FC", "Temp", "ER", "S/B", "Time", "P", "Size"]
sources = [ROOT / "work/completed_analysis_data.pkl", ROOT / "work/analysis_cohort.pkl"]
for y in ("H2", "LHV"):
    sources.extend(
        [ROOT / f"results/01_prediction/{y}_KNN/{f}" for f in ("model.joblib", "predictions.csv")]
    )


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


before = {str(p.relative_to(PROJECT)): digest(p) for p in sources}
d = pd.read_pickle(sources[0])
raw = pd.read_pickle(sources[1])
assert d.row_id.is_unique and len(d) == len(raw)
assert np.array_equal(d.row_id, raw.row_id)
assert np.isfinite(d[XCOL].to_numpy()).all()
models = {y: joblib.load(ROOT / f"results/01_prediction/{y}_KNN/model.joblib") for y in ("H2", "LHV")}
checks = {}
for y, m in models.items():
    assert list(m.feature_names_in_) == XCOL
    saved = pd.read_csv(ROOT / f"results/01_prediction/{y}_KNN/predictions.csv")
    aligned = raw.set_index("row_id").loc[saved.row_id]
    pred = m.predict(aligned[XCOL])
    diff = float(np.max(np.abs(pred - saved.Prediction.to_numpy())))
    assert diff < 1e-9, (y, diff)
    checks[y] = {
        "max_abs_difference_from_saved_predictions": diff,
        "parameters": m.named_steps["model"].get_params(),
    }
print("Saved prediction reproduction:", checks, flush=True)
TEMP = np.linspace(650, 1050, 41)
PAIR_GRIDS = {"ER": np.linspace(0.1, 0.4, 31), "S/B": np.linspace(0, 2.5, 51)}
base = d[XCOL].copy()
rows = []
summaries = []
comparisons = []
start = time.perf_counter()
with threadpool_limits(limits=2):
    for second, grid in PAIR_GRIDS.items():
        tt, ss = np.meshgrid(TEMP, grid)
        pairs = np.column_stack([tt.ravel(), ss.ravel()])
        total = len(pairs)
        values = {y: np.empty((total, len(d))) for y in models}
        for k in range(0, total, 32):
            sub = pairs[k : k + 32]
            x = pd.concat([base] * len(sub), ignore_index=True)
            x["Temp"] = np.repeat(sub[:, 0], len(d))
            x[second] = np.repeat(sub[:, 1], len(d))
            for y, m in models.items():
                values[y][k : k + len(sub)] = m.predict(x).reshape(len(sub), len(d))
            if k % 320 == 0:
                print(second, k, total, round(time.perf_counter() - start, 1), "s", flush=True)
        for y, pred in values.items():
            assert np.isfinite(pred).all() and (pred >= 0).all()
            if y == "H2":
                assert (pred <= 100).all()
            avg = pred.mean(axis=1)
            frame = pd.DataFrame(
                {
                    "Pair": f"Temp_{second.replace('/', '_')}",
                    "Outcome": y,
                    "Temp_C": pairs[:, 0],
                    "Second_variable": second,
                    "Second_value": pairs[:, 1],
                    "Mean_prediction": avg,
                    "Records_averaged": len(d),
                }
            )
            rows.append(frame)
            np.savez_compressed(
                OUT / f"individual_Temp_{second.replace('/', '_')}_{y}.npz",
                row_id=d.row_id.to_numpy(),
                Temp_C=pairs[:, 0],
                second=pairs[:, 1],
                prediction=pred,
            )
            imin, imax = int(avg.argmin()), int(avg.argmax())
            summaries.append(
                {
                    "Pair": frame.Pair.iloc[0],
                    "Outcome": y,
                    "grid_points": total,
                    "minimum": float(avg.min()),
                    "maximum": float(avg.max()),
                    "minimum_location": pairs[imin].tolist(),
                    "maximum_location": pairs[imax].tolist(),
                }
            )
            # Section 3.7 and supplementary Text S7. Grid boundaries are inclusive.
            regions = [(0.10, 0.20)] if second == "ER" else [(1.0, 1.5), (2.0, 2.5)]
            for tlo, thi in [(900, 1000), (1000, 1050)]:
                for low, high in regions:
                    win = (
                        (pairs[:, 0] >= tlo)
                        & (pairs[:, 0] <= thi)
                        & (pairs[:, 1] >= low - 1e-12)
                        & (pairs[:, 1] <= high + 1e-12)
                    )
                    comparisons.append(
                        dict(
                            Outcome=y,
                            Second_variable=second,
                            Temp_low=tlo,
                            Temp_high=thi,
                            Second_low=low,
                            Second_high=high,
                            Points=int(win.sum()),
                            Mean=float(avg[win].mean()),
                            Minimum=float(avg[win].min()),
                            Maximum=float(avg[win].max()),
                        )
                    )
            # Check three grid predictions independently of the batch assembly.
            for i in [0, total // 2, total - 1]:
                check = base.copy()
                check["Temp"] = pairs[i, 0]
                check[second] = pairs[i, 1]
                assert np.allclose(models[y].predict(check), pred[i], atol=1e-12, rtol=1e-12)
            print("FINISHED", summaries[-1], flush=True)
pd.concat(rows, ignore_index=True).to_csv(
    OUT / "surfaces.csv", index=False, encoding="utf-8-sig", float_format="%.15g"
)
pd.DataFrame(summaries).to_csv(
    OUT / "surface_summary.csv", index=False, encoding="utf-8-sig", float_format="%.15g"
)
pd.DataFrame(comparisons).to_csv(OUT / "regional_comparisons.csv", index=False, float_format="%.15g")
after = {str(p.relative_to(PROJECT)): digest(p) for p in sources}
assert before == after
report = {
    "source_sha256_before": before,
    "source_sha256_after": after,
    "source_files_unchanged": True,
    "python": sys.version,
    "sklearn": sklearn.__version__,
    "n_records": len(d),
    "feature_order": XCOL,
    "prediction_reproduction": checks,
    "aggregation": "Equal-weight arithmetic mean over all completed analysis records. Only the two plotted features are replaced.",
    "grid": {"Temp": [650, 1050, 41], "ER": [0.1, 0.4, 31], "S/B": [0, 2.5, 51]},
    "refitting": False,
    "reimputation": False,
    "smoothing": False,
    "prediction_filtering": False,
    "elapsed_seconds": time.perf_counter() - start,
    "summary": summaries,
}
(QA / "checks.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str))
print("COMPLETE", report["elapsed_seconds"], flush=True)
