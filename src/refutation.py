"""PT、RCC、DS检验各100次；保存原始重复估计，评分由ATE汇总阶段完成。"""

from pathlib import Path
import copy
import hashlib
import json
import os
import time
import warnings
import joblib
import numpy as np
import pandas as pd
from IPython.display import display
from recompute import ROOT, load_context, fit_model, safe, digest, save_table, write_json, log

OUT = ROOT / "results/04_refutation"
TESTS = ["PT", "RCC", "DS"]
MODELS = ["LDML", "CFDML", "NPDML"]
B = 100


def perturb(data, relation, kind, repeat, pair_id):
    rng = np.random.default_rng(np.random.SeedSequence([20261203, pair_id, TESTS.index(kind), repeat]))
    draw = data.copy(deep=True)
    spec = copy.deepcopy(relation)
    realization = {}
    if kind == "PT":
        order = rng.permutation(len(data))
        draw[spec["Treatment"]] = data[spec["Treatment"]].to_numpy()[order]
        realization["permuted_from_row_id"] = data.row_id.to_numpy()[order]
    elif kind == "RCC":
        draw["_rcc_noise"] = rng.standard_normal(len(draw))
        spec["W"] = [*spec["W"], "_rcc_noise"]
        spec["Adjustment_all"] = [*spec["Adjustment_all"], "_rcc_noise"]
        realization["random_common_cause"] = draw["_rcc_noise"].to_numpy()
    else:
        positions = rng.choice(len(draw), size=round(0.8 * len(draw)), replace=False)
        draw = draw.iloc[positions].copy().reset_index(drop=True)
    return draw, spec, realization


def run_group(t, y, family):
    OUT.mkdir(parents=True, exist_ok=True)
    cfg_path = ROOT / "config/dml.json"
    config, data, params = load_context()
    pair_id, r = next(
        (i, q) for i, q in enumerate(config["relations"]) if q["Treatment"] == t and q["Outcome"] == y
    )
    folder = OUT / f"{safe(t)}_{y}" / family
    folder.mkdir(parents=True, exist_ok=True)
    cfg_hash = digest(cfg_path)
    if (folder / "complete.json").exists():
        if json.loads((folder / "complete.json").read_text())["config_sha256"] != cfg_hash:
            raise RuntimeError("检查点配置不符")
        log(f"复用已完成 {t}→{y} {family} PT/RCC/DS各100次")
        display(pd.read_csv(folder / "repeat_results.csv"))
        return
    start = time.perf_counter()
    source_model = ROOT / "results/03_DML" / f"{safe(t)}_{y}" / family / "fitted_model.joblib"
    baseline = joblib.load(source_model)
    xx = data[[r["Moderator_X"]]].to_numpy(float)
    increment = r["Effect_increment"]
    baseline_effect = np.asarray(baseline.const_marginal_effect(xx)).reshape(-1) * increment
    a0 = float(baseline_effect.mean())
    saved = pd.read_csv(source_model.parent / "ate.csv").ATE.item()
    if not np.isclose(a0, saved, rtol=1e-10, atol=1e-10):
        raise RuntimeError(f"基准模型与保存ATE不一致 {a0} {saved}")
    write_json(
        {
            **r,
            "Family": family,
            "pair_id": pair_id,
            "config_sha256": cfg_hash,
            "baseline_model_sha256": digest(source_model),
            "baseline_ATE": a0,
        },
        folder / "configuration.json",
    )
    save_table(
        pd.DataFrame(
            {
                "row_id": data.row_id,
                "Moderator": data[r["Moderator_X"]],
                "Baseline_effect": baseline_effect,
            }
        ),
        folder / "baseline_individual_effects.csv",
    )
    rows = []
    for kind in TESTS:
        dest = folder / kind
        dest.mkdir(exist_ok=True)
        log(f"开始 {t}→{y} {family} {kind} 100次")
        for b in range(B):
            fp = dest / f"{b:03}.npz"
            if fp.exists():
                with np.load(fp) as z:
                    ate = float(z["ate"])
                    fit_n = int(z["fit_n"])
                    seconds = float(z["seconds"])
            else:
                draw, spec, realization = perturb(data, r, kind, b, pair_id)
                tick = time.perf_counter()
                try:
                    with warnings.catch_warnings(record=True) as seen:
                        warnings.simplefilter("always")
                        model = fit_model(draw, spec, family, params)
                        unit = np.asarray(model.const_marginal_effect(xx)).reshape(-1)
                    if not np.isfinite(unit).all():
                        raise FloatingPointError("非有限效应，不剔除本次、不补造值")
                    effect = unit * increment
                    ate = float(effect.mean())
                    fit_n = len(draw)
                    seconds = time.perf_counter() - tick
                    yr, tr, _, _ = model.residuals_
                    record = dict(
                        ate=np.array(ate),
                        effect=effect,
                        unit_effect=unit,
                        fit_n=np.array(fit_n),
                        seconds=np.array(seconds),
                        repeat=np.array(b),
                        config_sha256=np.array(cfg_hash),
                        fit_row_ids=draw.row_id.to_numpy(),
                        evaluation_row_ids=data.row_id.to_numpy(),
                        treatment=draw[t].to_numpy(),
                        outcome=draw[y].to_numpy(),
                        Y_residual=yr,
                        T_residual=tr,
                        **realization,
                    )
                    tmp = fp.with_suffix(".tmp.npz")
                    np.savez_compressed(tmp, **record)
                    tmp.replace(fp)
                    write_json(
                        [{"category": w.category.__name__, "message": str(w.message)} for w in seen],
                        dest / f"{b:03}_warnings.json",
                    )
                    del model
                except Exception as e:
                    write_json({"Test": kind, "repeat": b, "error": repr(e)}, folder / "failure.json")
                    raise
            rows.append(
                dict(
                    Treatment=t,
                    Outcome=y,
                    Model=family,
                    Test=kind,
                    Repeat=b,
                    Original_ATE=a0,
                    Perturbed_ATE=ate,
                    Fit_N=fit_n,
                    Evaluation_N=len(data),
                    Increment=increment,
                    Seconds=seconds,
                )
            )
            if (b + 1) % 25 == 0:
                save_table(pd.DataFrame(rows), folder / "repeat_results.csv")
                write_json(
                    {
                        "Treatment": t,
                        "Outcome": y,
                        "Model": family,
                        "Test": kind,
                        "repeat_completed": b + 1,
                        "completed_total": len(rows),
                        "updated": time.strftime("%F %T"),
                    },
                    folder / "progress.json",
                )
                log(f"{t}→{y} {family} {kind} {b + 1}/100；ATE={ate:.7g}")
        vals = np.array([q["Perturbed_ATE"] for q in rows if q["Test"] == kind])
    raw = pd.DataFrame(rows)
    save_table(raw, folder / "repeat_results.csv")
    write_json(
        {
            "complete": True,
            "config_sha256": cfg_hash,
            "N": len(raw),
            "seconds": time.perf_counter() - start,
        },
        folder / "complete.json",
    )
    display(raw)
