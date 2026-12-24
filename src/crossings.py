from pathlib import Path
import numpy as np, pandas as pd, json, hashlib

B = Path(__file__).resolve().parents[1]
OUT = B / "results/10_crossings"
OUT.mkdir(parents=True, exist_ok=True)
raw = pd.read_csv(B / "work/analysis_cohort.csv").set_index("row_id", drop=False)
done = pd.read_pickle(B / "work/completed_analysis_data.pkl").set_index("row_id", drop=False)
assert raw.index.equals(done.index) and len(raw) == 653
cfg = json.loads((B / "config/dml.json").read_text())
settings = [
    ("ER", "CO", "Size", 5.0),
    ("S/B", "CO", "Ash", 2.0),
    ("S/B", "CH4", "VM", 1.0),
    ("S/B", "CO2", "Temp", 25.0),
]
local = []
cross_summary = []
boot_relation = []
boot_roots = []
pointwise = []
records = []


def crossings(x, v):
    assert np.isfinite(v).all()
    out = []
    for i in range(len(x) - 1):
        if v[i] * v[i + 1] < 0:
            root = x[i] - v[i] * (x[i + 1] - x[i]) / (v[i + 1] - v[i])
            out.append((float(root), "negative_to_positive" if v[i] < 0 else "positive_to_negative", i))
    # Exact zeros would require reporting a point or plateau separately, not silently skipping it.
    assert not np.any(v == 0), "Exact zero/plateau requires explicit review"
    return out


for t, y, xcol, h in settings:
    rel = t.replace("/", "_") + "_" + y
    r = next(r for r in cfg["relations"] if r["Treatment"] == t and r["Outcome"] == y)
    fam = r["Selected_model"]
    sd = float(done[t].std(ddof=0))
    p = B / "results/06_CATE" / f"{rel}_{fam}" / "CATE.csv"
    cur = pd.read_csv(p)
    folder = B / "results/03_DML" / rel / fam
    cohort = pd.read_csv(folder.parent / "analysis_cohort.csv").set_index("row_id")
    assert np.array_equal(cohort.index, done.index)
    for c in [t, y, xcol] + r["W"]:
        assert np.allclose(cohort[c], done[c], rtol=0, atol=1e-10)
    residual_path = folder / "first_stage_residuals.npz"
    with np.load(residual_path) as z:
        assert np.array_equal(z["row_id"], done.index)
        residual = pd.Series(z["T_residual"].reshape(-1), index=done.index)
    grid = cur.Moderator_value.to_numpy()
    roots = crossings(grid, cur.CATE_full_fit.to_numpy())
    reps = []
    root_lists = []
    for j in range(100):
        pp = folder / "bootstrap" / f"{j:03}.npz"
        with np.load(pp) as z:
            assert z["iteration"] == j and np.isin(z["sample_row_ids"], done.index).all()
            v = z["curve_unit"].reshape(-1) * sd
            assert v.shape == grid.shape
            reps.append(v)
            br = crossings(grid, v)
            root_lists.append(br)
            for k, (root, direction, ix) in enumerate(br):
                boot_roots.append(
                    dict(
                        Relation=rel,
                        Iteration=j,
                        Root_index=k + 1,
                        Root=root,
                        Direction=direction,
                        Grid_left=grid[ix],
                        Grid_right=grid[ix + 1],
                    )
                )
    reps = np.array(reps)
    nroots = np.array([len(a) for a in root_lists])
    boot_relation.append(
        dict(
            Relation=rel,
            Original_roots=len(roots),
            No_crossing_N=int((nroots == 0).sum()),
            One_crossing_N=int((nroots == 1).sum()),
            Multiple_crossing_N=int((nroots > 1).sum()),
            Same_root_count_N=int((nroots == len(roots)).sum()),
            Max_crossing_N=int(nroots.max()),
            Positive_CI_points=int((cur.CI_low > 0).sum()),
            Negative_CI_points=int((cur.CI_high < 0).sum()),
        )
    )
    for target, direction, ix in roots:
        rootid = f"{rel}_{target:.5f}"
        matching = []
        near = []
        one_only = []
        for j, br in enumerate(root_lists):
            eligible = [v[0] for v in br if v[1] == direction]
            inside = [a for a in eligible if abs(a - target) <= h]
            near.append(len(inside))
            if eligible:
                matching.append(min(eligible, key=lambda v: abs(v - target)))
            if len(eligible) == 1:
                one_only.append(eligible[0])

        def q(v, p):
            return float(np.quantile(v, p)) if len(v) else np.nan

        cross_summary.append(
            dict(
                Root_ID=rootid,
                Relation=rel,
                Moderator=xcol,
                Root=target,
                Direction=direction,
                Primary_half_width=h,
                Same_direction_anywhere_N=len(matching),
                Same_direction_within_window_N=int((np.array(near) > 0).sum()),
                Multiple_same_direction_in_window_N=int((np.array(near) > 1).sum()),
                Nearest_same_direction_median=q(matching, 0.5),
                Nearest_same_direction_Q025=q(matching, 0.025),
                Nearest_same_direction_Q975=q(matching, 0.975),
                Unique_same_direction_N=len(one_only),
                Unique_direction_median=q(one_only, 0.5),
                Unique_direction_Q025=q(one_only, 0.025),
                Unique_direction_Q975=q(one_only, 0.975),
                Grid_left=grid[ix],
                Grid_right=grid[ix + 1],
                CI_left_low=cur.CI_low.iloc[ix],
                CI_left_high=cur.CI_high.iloc[ix],
                CI_right_low=cur.CI_low.iloc[ix + 1],
                CI_right_high=cur.CI_high.iloc[ix + 1],
            )
        )
        for factor in [0.5, 1.0, 2.0]:
            width = h * factor
            lo, hi = target - width, target + width
            observed = raw[xcol].notna() & raw[xcol].between(lo, hi)
            joint = observed & raw[t].notna()
            completed = done[xcol].between(lo, hi)
            xo = raw.loc[observed, xcol]
            tv = raw.loc[joint, t]
            res = residual.loc[completed]
            fullboth = raw[xcol].notna() & raw[t].notna()
            tm = raw.loc[joint, t].median()
            local.append(
                dict(
                    Root_ID=rootid,
                    Relation=rel,
                    Moderator=xcol,
                    Root=target,
                    Half_width=width,
                    Window_low=lo,
                    Window_high=hi,
                    Window_type={0.5: "narrow", 1.0: "primary", 2.0: "wide"}[factor],
                    Raw_X_N=int(observed.sum()),
                    Raw_X_left_N=int((xo < target).sum()),
                    Raw_X_right_N=int((xo > target).sum()),
                    Raw_X_sources=int(raw.loc[observed, "Reference"].nunique()),
                    Raw_XT_N=int(joint.sum()),
                    Raw_XT_sources=int(raw.loc[joint, "Reference"].nunique()),
                    Raw_T_missing_among_raw_X=int((observed & raw[t].isna()).sum()),
                    Raw_T_min=tv.min(),
                    Raw_T_Q25=tv.quantile(0.25),
                    Raw_T_median=tv.median(),
                    Raw_T_Q75=tv.quantile(0.75),
                    Raw_T_max=tv.max(),
                    Raw_T_unique=tv.nunique(),
                    Model_X_N=int(completed.sum()),
                    Model_X_imputed_N=int((completed & raw[xcol].isna()).sum()),
                    Model_T_imputed_N=int((completed & raw[t].isna()).sum()),
                    Residual_SD_local=res.std(ddof=1),
                    Residual_SD_global=residual.std(ddof=1),
                    Residual_negative_N=int((res < 0).sum()),
                    Residual_positive_N=int((res > 0).sum()),
                    Residual_SD_joint_observed=residual.loc[joint].std(ddof=1),
                    Bootstrap_same_direction_within_window_N=sum(
                        any(z[1] == direction and lo <= z[0] <= hi for z in br) for br in root_lists
                    ),
                )
            )
            if factor == 1:
                for rid in done.index[completed | observed]:
                    records.append(
                        dict(
                            Root_ID=rootid,
                            Relation=rel,
                            row_id=int(rid),
                            Reference=raw.loc[rid, "Reference"],
                            Raw_X=raw.loc[rid, xcol],
                            Model_X=done.loc[rid, xcol],
                            Raw_T=raw.loc[rid, t],
                            Model_T=done.loc[rid, t],
                            Raw_X_in_window=bool(observed.loc[rid]),
                            Model_X_in_window=bool(completed.loc[rid]),
                            T_residual=residual.loc[rid],
                        )
                    )
    for i, x in enumerate(grid):
        pointwise.append(
            dict(
                Relation=rel,
                Moderator_value=x,
                CATE=cur.CATE.iloc[i],
                CI_low=cur.CI_low.iloc[i],
                CI_high=cur.CI_high.iloc[i],
                Bootstrap_positive_N=int((reps[:, i] > 0).sum()),
                Bootstrap_negative_N=int((reps[:, i] < 0).sum()),
            )
        )
frames = {
    "crossing_stability": pd.DataFrame(cross_summary),
    "local_support": pd.DataFrame(local),
    "counts_by_curve": pd.DataFrame(boot_relation),
    "bootstrap_roots": pd.DataFrame(boot_roots),
    "pointwise": pd.DataFrame(pointwise),
    "local_records": pd.DataFrame(records),
}
with pd.ExcelWriter(OUT / "crossing_diagnostics.xlsx", engine="openpyxl") as writer:
    for name, frame in frames.items():
        frame.to_excel(writer, sheet_name=name, index=False)
for name in ["crossing_stability", "local_support", "counts_by_curve"]:
    frames[name].to_csv(OUT / (name + ".csv"), index=False, encoding="utf-8-sig")
(OUT / "summary.json").write_text(
    json.dumps(
        {k: json.loads(v.to_json(orient="records")) for k, v in frames.items() if k != "local_records"},
        ensure_ascii=False,
        indent=2,
    )
)
print(
    "\nLOCAL PRIMARY\n",
    frames["local_support"]
    .query("Window_type=='primary'")[
        [
            "Relation",
            "Root",
            "Half_width",
            "Raw_X_N",
            "Raw_X_left_N",
            "Raw_X_right_N",
            "Raw_X_sources",
            "Raw_XT_N",
            "Raw_XT_sources",
            "Raw_T_min",
            "Raw_T_max",
            "Raw_T_unique",
            "Model_X_N",
            "Model_X_imputed_N",
            "Model_T_imputed_N",
            "Residual_SD_local",
            "Residual_SD_global",
            "Residual_negative_N",
            "Residual_positive_N",
        ]
    ]
    .to_string(index=False),
)
print(
    "\nROOT STABILITY\n",
    frames["crossing_stability"][
        [
            "Relation",
            "Root",
            "Direction",
            "Same_direction_anywhere_N",
            "Same_direction_within_window_N",
            "Nearest_same_direction_median",
            "Nearest_same_direction_Q025",
            "Nearest_same_direction_Q975",
            "Unique_same_direction_N",
        ]
    ].to_string(index=False),
)
print("\nCURVE COUNTS\n", frames["counts_by_curve"].to_string(index=False))
print("\nFILES", OUT)
