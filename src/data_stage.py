from common import *

workbook = ROOT / "data/gasification.xlsx"
if not workbook.is_file():
    raise FileNotFoundError(
        "Place the approved input workbook at data/gasification.xlsx. See Data access in README.md."
    )
raw = pd.read_excel(workbook)
raw.columns = raw.columns.astype(str).str.strip()
raw.insert(0, "row_id", np.arange(len(raw)) + 2)  # 原始Excel行号，始终保留
raw = raw.dropna(subset=XCOL + YCOL, how="all").copy()
raw.to_excel(ROOT / "work/indexed_records.xlsx", index=False)
d = raw.copy()
d["P_original"] = d["P"]
d["Size_original"] = d["Size"]


def parse_size(v):
    if pd.isna(v):
        return np.nan
    n = re.findall(r"\d+\.?\d*", str(v))
    return np.mean([float(x) for x in n]) if n else np.nan


d["Size"] = d["Size"].map(parse_size)
for c in XCOL + YCOL:
    d[c] = pd.to_numeric(d[c], errors="coerce")
change = d["P"].eq(1.1)
d.loc[change, "P"] = 1.1 * 101.325
changes = d.loc[change, ["row_id", "Reference", "P_original", "P"]].copy()
changes["basis"] = "作者确认原值1.1为atm，统一换算为kPa"
save_table(changes, ROOT / "work/pressure_conversion.csv")
save_table(
    d.loc[d["P"].eq(205), ["row_id", "Reference", "P_original", "P"]], ROOT / "work/pressure_review.csv"
)
save_table(
    d.loc[
        d["Size_original"].astype(str).str.contains(r"[x×*]", regex=True),
        ["row_id", "Size_original", "Size"],
    ],
    ROOT / "work/size_parsing.csv",
)
missing = pd.DataFrame(
    {
        "Variable": XCOL + YCOL,
        "Missing_N": [int(d[c].isna().sum()) for c in XCOL + YCOL],
        "Total_N": len(d),
        "Unit": [UNITS[c] for c in XCOL + YCOL],
    }
)
missing["Missing_pct"] = 100 * missing.Missing_N / missing.Total_N
common = d.dropna(subset=YCOL).copy().reset_index(drop=True)
tr, te = train_test_split(np.arange(len(common)), test_size=0.2, random_state=42)
common["split"] = "test"
common.loc[tr, "split"] = "train"
common["partition_order"] = -1
common.loc[tr, "partition_order"] = np.arange(len(tr))
common.loc[te, "partition_order"] = np.arange(len(te))
common["cv_fold"] = -1
for fold, (_, v) in enumerate(KFold(5, shuffle=True, random_state=42).split(tr)):
    common.loc[tr[v], "cv_fold"] = fold
# 预测完整数据保留NaN；各模型和各交叉验证折独立拟合插补器。
d.to_pickle(ROOT / "work/clean_unimputed.pkl")
common.to_pickle(ROOT / "work/analysis_cohort.pkl")
save_table(d, ROOT / "work/clean_unimputed.csv")
save_table(common, ROOT / "work/analysis_cohort.csv")
book(
    ROOT / "work/data_split.xlsx",
    {
        "clean_unimputed": d,
        "prediction_cohort": common,
        "missing": missing,
        "observed_stats": d[XCOL + YCOL].describe().T.rename_axis("Variable").reset_index(),
        "sample_counts": pd.DataFrame(
            [
                {"Stage": "raw_substantive", "N": len(d)},
                {"Stage": "all_five_targets_observed", "N": len(common)},
                {"Stage": "prediction_train", "N": len(tr)},
                {"Stage": "prediction_test", "N": len(te)},
            ]
        ),
    },
)
assert len(common) == 653 and len(changes) == 8
# Table S4 counts missing inputs in the outcome-complete cohort.
table_s4 = common[XCOL].isna().sum().rename("Missing_N").rename_axis("Feature").reset_index()
table_s4["Missing_pct"] = 100 * table_s4.Missing_N / len(common)
save_table(table_s4, ROOT / "work/missing_inputs.csv")
log(
    f"数据阶段完成：{len(d)}条原始实质记录，{len(common)}条共同目标记录，训练{len(tr)}、测试{len(te)}；压力修正{len(changes)}条"
)
display(missing)
