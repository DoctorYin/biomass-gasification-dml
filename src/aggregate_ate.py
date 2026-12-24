"""汇总ATE与PT/RCC/DS：逐组3IQR、千级剔除、负指数评分。"""

from common import *

OUT = RESULT / "05_robustness"
KEYS = ["Treatment", "Outcome", "Model"]
TESTS = ["PT", "RCC", "DS"]


def select_values(raw, column, keys):
    frames = []
    for _, group in raw.groupby(keys, sort=False):
        g = group.copy()
        values = g[column].to_numpy()
        q1, q3 = np.quantile(values, [0.25, 0.75], method="linear")
        iqr = q3 - q1
        low, high = q1 - 3 * iqr, q3 + 3 * iqr
        g["Q1_before"] = q1
        g["Q3_before"] = q3
        g["IQR_before"] = iqr
        g["Lower_3IQR"] = low
        g["Upper_3IQR"] = high
        g["Removed"] = (values < low) | (values > high)
        g["Removal_reason"] = np.where(
            values < low, "below Q1-3IQR", np.where(values > high, "above Q3+3IQR", "retained")
        )
        g["Removed_abs1000"] = np.abs(values) >= 1000
        frames.append(g)
    decisions = pd.concat(frames, ignore_index=True)
    return decisions, decisions.loc[~decisions.Removed & ~decisions.Removed_abs1000].copy()


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    config = json.loads((ROOT / "config/dml.json").read_text())
    all_ate = []
    all_ref = []
    estimates = []
    split_estimates = []
    for r in config["relations"]:
        t, y = r["Treatment"], r["Outcome"]
        for model in ["LDML", "CFDML", "NPDML"]:
            folder = RESULT / "03_DML" / f"{safe(t)}_{y}" / model
            q = pd.read_csv(folder / "bootstrap_ate.csv")
            q["Treatment"] = t
            q["Outcome"] = y
            q["Model"] = model
            q["Selected_final"] = model == r["Selected_model"]
            all_ate.append(q)
            estimates.append(pd.read_csv(folder / "ate.csv"))
            split_estimates.append(pd.read_csv(folder / "train_test.csv"))
            all_ref.append(
                pd.read_csv(RESULT / "04_refutation" / f"{safe(t)}_{y}" / model / "repeat_results.csv")
            )
    adec, akept = select_values(pd.concat(all_ate, ignore_index=True), "ATE", KEYS)
    rdec, rkept = select_values(pd.concat(all_ref, ignore_index=True), "Perturbed_ATE", KEYS + ["Test"])
    save_table(adec, OUT / "ate_screening.csv")
    save_table(akept, OUT / "retained_ate.csv")
    save_table(rdec, OUT / "refutation_screening.csv")
    save_table(rkept, OUT / "retained_refutations.csv")
    detail = []
    for key, g in rkept.groupby(KEYS + ["Test"], sort=False):
        a0 = float(g.Original_ATE.iloc[0])
        mean = float(g.Perturbed_ATE.mean())
        relative = (abs(mean) if key[-1] == "PT" else abs(mean - a0)) / (abs(a0) + 1e-8)
        detail.append(
            dict(zip(KEYS + ["Test"], key))
            | dict(
                Original_ATE=a0,
                Mean_ATE=mean,
                Retained_N=len(g),
                Relative_deviation=relative,
                Score=float(np.exp(-relative)),
            )
        )
    detail = pd.DataFrame(detail)
    scores = detail.pivot(index=KEYS, columns="Test", values="Score")[TESTS].reset_index()
    scores["Overall"] = scores[TESTS].mean(axis=1)
    scores = pd.concat(all_ate)[KEYS].drop_duplicates().merge(scores, on=KEYS, validate="one_to_one")
    save_table(detail, OUT / "score_details.csv")
    save_table(scores, OUT / "scores.csv")
    save_table(pd.concat(estimates, ignore_index=True), OUT / "ate_estimates.csv")
    save_table(pd.concat(split_estimates, ignore_index=True), OUT / "train_test_ate.csv")
    book(
        OUT / "robustness.xlsx",
        {
            "ATE_retained": akept,
            "ATE_decisions": adec,
            "Refutation_retained": rkept,
            "Refutation_decisions": rdec,
            "Scores": scores,
            "Score_details": detail,
        },
    )
    display(scores)


if __name__ == "__main__":
    run()
