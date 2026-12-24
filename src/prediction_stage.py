from common import *

d = pd.read_pickle(ROOT / "work/analysis_cohort.pkl")
tr = d[d.split.eq("train")].sort_values("partition_order").index.to_numpy()
te = d[d.split.eq("test")].sort_values("partition_order").index.to_numpy()
expected_tr, expected_te = train_test_split(np.arange(len(d)), test_size=0.2, random_state=42)
assert np.array_equal(tr, expected_tr) and np.array_equal(te, expected_te), (
    "训练/测试行顺序必须与原train_test_split一致"
)
X = d[XCOL]
out = RESULT / "01_prediction"
out.mkdir(exist_ok=True)
records = []
folds = []
preds = []
for y in YCOL:
    for name in ["AdaBoost", "XGBoost", "GBM", "SVM", "RF", "MLP", "KNN", "LightGBM"]:
        key = f"{y}_{name}"
        base = out / key
        base.mkdir(exist_ok=True)
        if (base / "complete.json").exists():
            records.extend(json.loads((base / "metrics.json").read_text()))
            folds.extend(json.loads((base / "folds.json").read_text()))
            preds.append(pd.read_csv(base / "predictions.csv"))
            log(f"复用已完成 {key}")
            continue
        start = time.perf_counter()
        oof = np.full(len(d), np.nan)
        ff = []
        for fold, (a, b) in enumerate(KFold(5, shuffle=True, random_state=42).split(tr)):
            model = pipeline_for(y, name)
            model.fit(X.iloc[tr[a]], d[y].iloc[tr[a]])
            yp = model.predict(X.iloc[tr[b]])
            oof[tr[b]] = yp
            ff.append({"Target": y, "Model": name, "Fold": fold, **measures(d[y].iloc[tr[b]], yp)})
            joblib.dump(model, base / f"fold_{fold}.joblib", compress=3)
        model = pipeline_for(y, name)
        model.fit(X.iloc[tr], d[y].iloc[tr])
        yp = model.predict(X)
        rr = [
            {"Target": y, "Model": name, "Split": tag, **measures(d[y].iloc[ii], pp)}
            for tag, ii, pp in [("train", tr, yp[tr]), ("test", te, yp[te]), ("oof_train", tr, oof[tr])]
        ]
        for r in rr:
            r["CV_R2_mean"] = float(np.mean([f["R2"] for f in ff]))
            r["CV_R2_std"] = float(np.std([f["R2"] for f in ff], ddof=1))
            r["CV_RMSE_mean"] = float(np.mean([f["RMSE"] for f in ff]))
            r["CV_RMSE_std"] = float(np.std([f["RMSE"] for f in ff], ddof=1))
            r["Seconds"] = time.perf_counter() - start
            r["Fixed_original_main"] = name == MAIN[y]
        pp = pd.DataFrame(
            {
                "row_id": d.row_id,
                "Target": y,
                "Model": name,
                "Split": d.split,
                "Observed": d[y],
                "Prediction": yp,
                "OOF_prediction": oof,
                "CV_fold": d.cv_fold,
            }
        )
        joblib.dump(model, base / "model.joblib", compress=3)
        write_json(rr, base / "metrics.json")
        write_json(ff, base / "folds.json")
        write_json(model.get_params(), base / "full_configuration.json")
        save_table(pp, base / "predictions.csv")
        write_json({"done": True, "seconds": time.perf_counter() - start}, base / "complete.json")
        records.extend(rr)
        folds.extend(ff)
        preds.append(pp)
        log(f"{key}完成；test R²={rr[1]['R2']:.5f}，{time.perf_counter() - start:.1f}s")
metrics = pd.DataFrame(records)
fold_df = pd.DataFrame(folds)
predictions = pd.concat(preds, ignore_index=True)
save_table(metrics, out / "metrics.csv")
save_table(fold_df, out / "fold_metrics.csv")
save_table(predictions, out / "predictions_all.csv")
book(
    out / "predictive_models.xlsx",
    {
        "metrics": metrics,
        "fold_metrics": fold_df,
        "predictions": predictions,
        "fixed_main_families": pd.DataFrame(list(MAIN.items()), columns=["Target", "Model"]),
    },
)
# 同一训练集预处理器完成653条共同分析数据，供DML、双SHAP和描述性图读取。预测训练入口仍使用各折未插补输入。
pre = joblib.load(out / "LHV_KNN/model.joblib")[:-1]
xt = pre.transform(X)
xraw = pre.named_steps["scale"].inverse_transform(xt)
processed = d.copy()
processed[XCOL] = xraw
processed.to_pickle(ROOT / "work/completed_analysis_data.pkl")
processed.to_excel(ROOT / "work/completed.xlsx", index=False)
assert len(metrics) == 120 and len(fold_df) == 200 and len(predictions) == 653 * 40
log("40组固定超参数模型及200折验证完成；五个目标采用配置中的最优预测模型。")
display(metrics[metrics.Split.eq("test")])

save_table(
    processed[XCOL + YCOL].describe().T.rename_axis("Variable").reset_index(),
    out / "descriptive_statistics.csv",
)

missing_flags = d[XCOL].isna().add_suffix("_was_imputed")
missing_flags.insert(0, "row_id", processed.row_id.to_numpy())
save_table(missing_flags, ROOT / "work/imputation_flags.csv")
