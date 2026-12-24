from common import *
import shap, shutil
from pygam import LinearGAM, s as gam_s

D = pd.read_pickle(ROOT / "work/completed_analysis_data.pkl")
RAW = pd.read_pickle(ROOT / "work/analysis_cohort.pkl")
OUT = ROOT / "results/02_dual_shap"
OUT.mkdir(parents=True, exist_ok=True)
TREE = ["GBM", "LightGBM", "RF", "XGBoost", "AdaBoost"]


def explain(model, x, train_x, n=220, bg_n=80, nsamples=300, seed=42, all_tree=False, mode="main"):
    ix = (
        np.arange(len(x))
        if all_tree
        else np.sort(np.random.default_rng(seed).choice(len(x), min(n, len(x)), replace=False))
    )
    bi = np.sort(
        np.random.default_rng(seed + 50).choice(len(train_x), min(bg_n, len(train_x)), replace=False)
    )
    pre = model[:-1]
    est = model[-1]
    xe = pre.transform(x.iloc[ix])
    bg = pre.transform(train_x.iloc[bi])
    if isinstance(est, (GradientBoostingRegressor, LGBMRegressor, RandomForestRegressor, XGBRegressor)):
        ex = shap.TreeExplainer(est)
        sv = ex.shap_values(xe, check_additivity=True)
    else:
        ex = shap.KernelExplainer(est.predict, bg)
        np.random.seed(seed)
        sv = ex.shap_values(xe, nsamples=nsamples, l1_reg="num_features(10)", silent=True)
    sv = np.asarray(sv)
    base = float(np.asarray(ex.expected_value).reshape(-1)[0])
    pp = est.predict(xe)
    residual = pp - (base + sv.sum(axis=1))
    assert np.max(np.abs(residual)) < 1e-4, f"SHAP分解不一致: {np.max(np.abs(residual))}"
    # 还原真实单位，保证SHAP图横轴与实际传入模型的值一致。
    vals = pre.named_steps["scale"].inverse_transform(xe)
    return ix, bi, sv, vals, base, pp, residual


dual = []
primary = []
auxmetrics = []
for y in YCOL:
    for t in TS:
        fs = [f for f in XCOL if f != t]
        pair = OUT / f"dual_{safe(t)}_{y}"
        pair.mkdir(exist_ok=True)
        imps = {}
        for role, target in [("Treatment", t), ("Outcome", y)]:
            f = pair / f"{role}.npz"
            mp = pair / f"{role}.joblib"
            if f.exists() and (pair / f"{role}_metrics.json").exists():
                z = np.load(f)
                sv = z["shap"]
                vals = z["values"]
                ix = z["ix"]
                bi = z["bi"]
                metrics = json.loads((pair / f"{role}_metrics.json").read_text())
            else:
                if mp.exists() and (pair / f"{role}_metrics.json").exists():
                    m = joblib.load(mp)
                    metrics = json.loads((pair / f"{role}_metrics.json").read_text())
                else:
                    metrics = []
                    for fold, (a, b) in enumerate(KFold(5, shuffle=True, random_state=42).split(D)):
                        m = pipeline_for(y, MAIN[y])
                        m.fit(D.iloc[a][fs], D.iloc[a][target])
                        pred = m.predict(D.iloc[b][fs])
                        metrics.append(
                            {
                                "Treatment": t,
                                "Outcome": y,
                                "Role": role,
                                "Family": MAIN[y],
                                "Fold": fold,
                                **measures(D.iloc[b][target], pred),
                            }
                        )
                    m = pipeline_for(y, MAIN[y])
                    m.fit(D[fs], D[target])
                    joblib.dump(m, mp, compress=3)
                ix, bi, sv, vals, expected, pp, resid = explain(
                    m,
                    D[fs],
                    D[fs],
                    n=120,
                    bg_n=60,
                    nsamples=200,
                    all_tree=MAIN[y] in TREE,
                    mode="dual",
                    seed=42 + (TS.index(t) * len(YCOL) + YCOL.index(y) + 1) * 100,
                )
                np.savez_compressed(
                    f,
                    shap=sv,
                    values=vals,
                    ix=ix,
                    bi=bi,
                    row_id=D.iloc[ix].row_id.to_numpy(),
                    expected=expected,
                    prediction=pp,
                    residual=resid,
                )
                write_json(metrics, pair / f"{role}_metrics.json")
            auxmetrics.extend(metrics)
            importance_abs = np.abs(sv).mean(axis=0)
            imps[role] = 100 * importance_abs / importance_abs.sum()
        q = pd.DataFrame({"Feature": fs, "SHAP_T_pct": imps["Treatment"], "SHAP_Y_pct": imps["Outcome"]})
        q["Rank_T"] = q.SHAP_T_pct.rank(method="first", ascending=False).astype(int)
        q["Rank_Y"] = q.SHAP_Y_pct.rank(method="first", ascending=False).astype(int)
        q["Joint_SHAP_Score"] = np.sqrt(q.SHAP_T_pct * q.SHAP_Y_pct)
        q["In_top5_both"] = (q.Rank_T <= 5) & (q.Rank_Y <= 5)
        q["Treatment"] = t
        q["Outcome"] = y
        q["Family"] = MAIN[y]
        candidate = q[q.In_top5_both].sort_values("Joint_SHAP_Score", ascending=False)
        primary.append(
            {
                "Treatment": t,
                "Outcome": y,
                "Primary_Candidate": candidate.iloc[0].Feature if len(candidate) else None,
                "All_top5_intersection": ";".join(candidate.Feature),
                "Interpretation": "predictive candidate ranking; causal configuration recorded independently",
            }
        )
        dual.append(q)
        save_table(q, pair / "screening.csv")
        log(f"双SHAP {t}→{y}完成")
save_table(pd.concat(dual), OUT / "dual_importance.csv")
save_table(pd.DataFrame(primary), OUT / "dual_primary.csv")
save_table(pd.DataFrame(auxmetrics), OUT / "dual_cv_metrics.csv")
book(
    OUT / "dual_shap.xlsx",
    {
        "screening": pd.concat(dual),
        "primary": pd.DataFrame(primary),
        "cv_metrics": pd.DataFrame(auxmetrics),
    },
)
log("SHAP与双SHAP计算完成。")
display(pd.DataFrame(primary))
