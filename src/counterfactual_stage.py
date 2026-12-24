from common import *

CONFIG = json.loads((ROOT / "config/dml.json").read_text())
RESULT = ROOT / "results/07_counterfactual"
RESULT.mkdir(parents=True, exist_ok=True)
rows = []
for r in CONFIG["relations"]:
    t, y, family = r["Treatment"], r["Outcome"], r["Selected_model"]
    p = ROOT / "results/03_DML" / f"{t.replace('/', '_')}_{y}" / family
    z = np.load(p / "counterfactual_individual.npz")
    grid = np.linspace(z["interventions"][0], z["interventions"][-1], 70)
    # 本轮模型对处理变量为线性，线性插值在保存干预范围内精确还原其响应。
    response = np.array([np.interp(grid, z["interventions"], row) for row in z["counterfactual"]])
    rows.append(
        pd.DataFrame(
            {
                "Treatment": t,
                "Outcome": y,
                "Model": family,
                "row_id": np.repeat(z["row_id"], len(grid)),
                "Intervention_Value": np.tile(grid, len(z["row_id"])),
                "Counterfactual_Prediction": response.ravel(),
            }
        )
    )
points = pd.concat(rows, ignore_index=True)

y = points.Counterfactual_Prediction
gas = points.Outcome.isin(["H2", "CO", "CO2", "CH4"])
negative = y.lt(0)
above100 = gas & y.gt(100)
invalid = negative | above100
removed = points.loc[invalid].copy()
removed["Deletion_reason"] = np.where(negative.loc[invalid], "Below_zero", "Gas_above_100")
kept = points.loc[~invalid].copy()
removed.to_csv(
    RESULT / "excluded_scenarios.csv", index=False, encoding="utf-8-sig", float_format="%.17g"
)
kept.to_csv(RESULT / "retained_scenarios.csv", index=False, encoding="utf-8-sig", float_format="%.17g")
keys = ["Treatment", "Outcome", "Model"]
audit = points.assign(
    Below_zero=negative.astype(int), Gas_above_100=above100.astype(int), Deleted=invalid.astype(int)
)
summary = (
    audit.groupby(keys, sort=False)
    .agg(
        Before_N=("row_id", "size"),
        Below_zero_N=("Below_zero", "sum"),
        Gas_above_100_N=("Gas_above_100", "sum"),
        Deleted_N=("Deleted", "sum"),
        Before_min=("Counterfactual_Prediction", "min"),
        Before_max=("Counterfactual_Prediction", "max"),
    )
    .reset_index()
)
after = (
    kept.groupby(keys, sort=False)
    .agg(
        After_N=("row_id", "size"),
        After_min=("Counterfactual_Prediction", "min"),
        After_max=("Counterfactual_Prediction", "max"),
    )
    .reset_index()
)
summary = summary.merge(after, on=keys)
summary["Deleted_percent"] = 100 * summary.Deleted_N / summary.Before_N
summary.to_csv(RESULT / "scenario_summary.csv", index=False, encoding="utf-8-sig", float_format="%.17g")
assert len(kept) + len(removed) == len(points)
assert (kept.Counterfactual_Prediction >= 0).all()
assert (kept.loc[kept.Outcome != "LHV", "Counterfactual_Prediction"] <= 100).all()
display(summary)
print("删除", len(removed), "保留", len(kept), "占比", len(removed) / len(points) * 100)

grid = (
    kept.groupby(["Treatment", "Outcome", "Model", "Intervention_Value"], sort=False)
    .agg(
        Retained_N=("row_id", "size"),
        Mean=("Counterfactual_Prediction", "mean"),
        Minimum=("Counterfactual_Prediction", "min"),
        Maximum=("Counterfactual_Prediction", "max"),
    )
    .reset_index()
)
grid.to_csv(RESULT / "scenario_means.csv", index=False, encoding="utf-8-sig", float_format="%.17g")
display(grid)
