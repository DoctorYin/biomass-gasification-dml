Plot_Outcomes = ["LHV", "H2", "CO", "CO2", "CH4"]
Plot_Treatments = ["Temp", "ER", "S/B"]
Models = ["LDML", "CFDML", "NPDML"]
colors = {"LDML": "#56B4E9", "CFDML": "#F4A6A6", "NPDML": "#76C7C0"}
fig = plt.figure(figsize=(16, 16))
gs = GridSpec(5, 4, width_ratios=[1, 1, 1, 1.1], wspace=0.45, hspace=0.38)
letters = list(string.ascii_lowercase)
panel = 0
for i, outcome in enumerate(Plot_Outcomes):
    for j, treatment in enumerate(Plot_Treatments):
        ax = fig.add_subplot(gs[i, j])
        temp = Bootstrap_df[
            (Bootstrap_df["Treatment"] == treatment) & (Bootstrap_df["Outcome"] == outcome)
        ]
        box_data = []
        mean_values = []
        for model in Models:
            values = temp[temp["Model"] == model]["ATE"].dropna().values
            box_data.append(values)
            mean_values.append(np.mean(values))
        bp = ax.boxplot(
            box_data,
            widths=0.45,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "black", "linewidth": 1.2},
        )
        for patch, color in zip(bp["boxes"], colors.values()):
            patch.set_facecolor(color)
            patch.set_alpha(0.65)
        for model, mean, color in zip(Models, mean_values, colors.values()):
            ax.axhline(mean, color=color, linestyle="--", linewidth=1.1, label=f"{model} ({mean:.3f})")
        ax.axhline(0, color="gray", linestyle=":", linewidth=0.8)
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax + (ymax - ymin) * 0.25)
        ax.legend(
            fontsize=7,
            frameon=True,
            facecolor="white",
            framealpha=0.8,
            edgecolor="none",
            loc="upper left",
            handlelength=1.2,
        )
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(Models, fontsize=11)
        ax.set_ylabel("ATE", fontsize=12)
        for spine in ax.spines.values():
            spine.set_linewidth(1)
        ax.text(
            -0.18, 1.08, f"({letters[panel]})", transform=ax.transAxes, fontsize=14, fontweight="bold"
        )
        panel += 1
ax = fig.add_subplot(gs[:, 3])
Refutation_df["Relation"] = Refutation_df["Treatment"] + "→" + Refutation_df["Outcome"]
heat = Refutation_df.pivot(index="Relation", columns="Model", values="Overall")
order = []
for t in ["Temp", "ER", "S/B"]:
    for o in ["LHV", "H2", "CO", "CO2", "CH4"]:
        order.append(t + "→" + o)
heat = heat.reindex(index=order, columns=Models)


def label_format(x):
    x = x.replace("H2", "H₂")
    x = x.replace("CO2", "CO₂")
    x = x.replace("CH4", "CH₄")
    return x


cmap = LinearSegmentedColormap.from_list("DML_color", ["#F4A6A6", "#56B4E9", "#76C7C0"])
nrow, ncol = heat.shape
for i, row in enumerate(heat.index):
    for j, col in enumerate(heat.columns):
        value = heat.loc[row, col]
        rect = FancyBboxPatch(
            (j + 0.15, nrow - i - 1 + 0.15),
            0.7,
            0.7,
            boxstyle="round,pad=0.05,rounding_size=0.12",
            linewidth=0,
            facecolor=cmap(value),
        )
        ax.add_patch(rect)
ax.set_xlim(0, ncol)
ax.set_ylim(0, nrow)
ax.set_xticks(np.arange(ncol) + 0.5)
ax.set_xticklabels(Models, fontsize=11)
ax.set_yticks(np.arange(nrow) + 0.5)
ax.set_yticklabels([label_format(x) for x in heat.index[::-1]], fontsize=9, fontfamily="Times New Roman")
ax.tick_params(length=0)
for spine in ax.spines.values():
    spine.set_visible(False)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax, fraction=0.035, pad=0.06)
cbar.set_label("Robustness index", fontsize=11)
cbar.ax.tick_params(labelsize=10)
ax.text(-0.18, 1.03, "(p)", transform=ax.transAxes, fontsize=14, fontweight="bold")
