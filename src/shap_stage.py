from common import *
import shap, shutil
from pygam import LinearGAM, s as gam_s

D = pd.read_pickle(ROOT / "work/completed_analysis_data.pkl")
RAW = pd.read_pickle(ROOT / "work/analysis_cohort.pkl")
OUT = ROOT / "results/02_shap"
OUT.mkdir(parents=True, exist_ok=True)
Xtest = RAW[RAW.split.eq("test")].sort_values("partition_order").iloc[:120]
train = RAW[RAW.split.eq("train")].sort_values("partition_order")
bi = np.random.RandomState(42).permutation(len(train))[:80]
save_table(Xtest, OUT / "test_sample.csv")
save_table(train.iloc[bi], OUT / "background_sample.csv")
GROUP = {
    **dict.fromkeys(["C", "H", "O", "N", "S"], "Ultimate composition"),
    **dict.fromkeys(["Mois", "Ash", "VM", "FC"], "Proximate composition"),
    **dict.fromkeys(["Temp", "ER", "S/B", "Time", "P", "Size"], "Gasification conditions"),
}
# %% 普通SHAP：三目标使用保存的XGBoost，120条记录不变
records = {k: [] for k in ["importance", "points", "curves", "zero_crossings"]}
for target in YCOL:
    dest = OUT / target
    dest.mkdir(exist_ok=True)
    model = joblib.load(ROOT / f"results/01_prediction/{target}_{MAIN[target]}/model.joblib")
    xm = model[:-1].transform(Xtest[XCOL])
    est = model[-1]
    if MAIN[target] == "KNN":
        bg = model[:-1].transform(train.iloc[bi][XCOL])
        explainer = shap.KernelExplainer(est.predict, bg)
        np.random.seed(42)
        sv = np.asarray(explainer.shap_values(xm, nsamples=300, l1_reg="num_features(10)", silent=True))
    else:
        explainer = shap.TreeExplainer(est)
        sv = np.asarray(explainer.shap_values(xm, check_additivity=True))
    expected = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    pp = est.predict(xm)
    residual = pp - expected - sv.sum(axis=1)
    values = model[:-1].named_steps["scale"].inverse_transform(xm)
    np.savez_compressed(
        dest / "explanation.npz",
        shap=sv,
        values=values,
        expected=expected,
        prediction=pp,
        residual=residual,
        row_id=Xtest.row_id.to_numpy(),
        bi=bi,
        ix=Xtest.index.to_numpy(),
    )
    joblib.dump(model, dest / "model.joblib", compress=3)
    importance = np.abs(sv).mean(axis=0)
    for j, feature in enumerate(XCOL):
        xx = values[:, j]
        yy = sv[:, j]
        grid = np.linspace(xx.min(), xx.max(), 200)
        order = np.argsort(xx)
        if MAIN[target] == "KNN" and len(np.unique(xx)) < 4:
            for subset in ["Main", "SI"]:
                records["importance"].append(
                    dict(
                        Target=target,
                        Subset=subset,
                        Feature=feature,
                        Mean_abs_SHAP=importance[j],
                        Importance_pct=100 * importance[j] / importance.sum(),
                        Group=GROUP[feature],
                        N=120,
                        Model=MAIN[target],
                    )
                )
                records["points"].extend(
                    dict(
                        Target=target,
                        Subset=subset,
                        row_id=int(Xtest.row_id.iloc[i]),
                        Feature=feature,
                        Value=xx[i],
                        SHAP=yy[i],
                        Prediction=pp[i],
                        Expected_value=expected,
                        Additivity_residual=residual[i],
                        Unit=UNITS[feature],
                    )
                    for i in range(120)
                )
            continue
        gam = LinearGAM(gam_s(0, n_splines=min(20, max(6, len(xx) // 5)))).gridsearch(
            xx[order, None], yy[order], progress=False
        )
        fit = gam.predict(grid[:, None])
        ci = gam.confidence_intervals(grid[:, None], width=0.95)
        joblib.dump(gam, dest / f"GAM_Main_{safe(feature)}.joblib", compress=3)
        shutil.copy2(dest / f"GAM_Main_{safe(feature)}.joblib", dest / f"GAM_SI_{safe(feature)}.joblib")
        for subset in ["Main", "SI"]:
            records["importance"].append(
                dict(
                    Target=target,
                    Subset=subset,
                    Feature=feature,
                    Mean_abs_SHAP=importance[j],
                    Importance_pct=100 * importance[j] / importance.sum(),
                    Group=GROUP[feature],
                    N=120,
                    Model=MAIN[target],
                )
            )
            records["points"].extend(
                dict(
                    Target=target,
                    Subset=subset,
                    row_id=int(Xtest.row_id.iloc[i]),
                    Feature=feature,
                    Value=xx[i],
                    SHAP=yy[i],
                    Prediction=pp[i],
                    Expected_value=expected,
                    Additivity_residual=residual[i],
                    Unit=UNITS[feature],
                )
                for i in range(120)
            )
            records["curves"].extend(
                dict(
                    Target=target,
                    Subset=subset,
                    Feature=feature,
                    Value=g,
                    Fit=fit[k],
                    CI_low=ci[k, 0],
                    CI_high=ci[k, 1],
                    Local_N=int((np.abs(xx - g) <= np.ptp(grid) / 20).sum()),
                    Unit=UNITS[feature],
                    Interval="GAM conditional mean interval",
                )
                for k, g in enumerate(grid)
            )
            for k in np.flatnonzero(fit[:-1] * fit[1:] < 0):
                crossing = float(grid[k] - fit[k] * (grid[k + 1] - grid[k]) / (fit[k + 1] - fit[k]))
                records["zero_crossings"].append(
                    dict(
                        Target=target,
                        Subset=subset,
                        Feature=feature,
                        Crossing=crossing,
                        Unit=UNITS[feature],
                        Local_N=int((np.abs(xx - crossing) <= np.ptp(grid) / 20).sum()),
                        Meaning="GAM fitted SHAP zero crossing",
                    )
                )
    for name, rows in records.items():
        save_table(pd.DataFrame(rows), OUT / f"{name}.csv")
    log(f"{target} {MAIN[target]} SHAP及15条GAM完成；120条测试记录")
with pd.ExcelWriter(OUT / "shap.xlsx") as writer:
    for name, rows in records.items():
        pd.DataFrame(rows).to_excel(writer, sheet_name=name, index=False)
