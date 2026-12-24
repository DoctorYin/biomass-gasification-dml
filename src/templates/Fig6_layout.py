fig, axes = plt.subplots(3, 5, figsize=(20, 10.8))
fig.patch.set_facecolor("white")
axes = axes.flatten()
plot_idx = 0

for treatment in treatment_cols:
    for outcome in outcome_cols:
        ax = axes[plot_idx]

        sub_df = cf_all_df[
            (cf_all_df["Treatment"] == treatment) & (cf_all_df["Outcome"] == outcome)
        ].copy()

        x = sub_df["Intervention_Value"].values
        y = sub_df["Counterfactual_Prediction"].values

        density_scatter(ax, x, y)
        add_smooth_trend(ax, x, y)

        # Panel label: placed near the left upper border, not as a title
        ax.text(
            -0.17,
            1.04,
            subplot_letters[plot_idx],
            transform=ax.transAxes,
            fontsize=FONT_PANEL,
            fontweight="bold",
            fontfamily="Times New Roman",
            ha="left",
            va="bottom",
        )

        # No subplot title
        ax.set_title("")

        ax.set_xlabel(
            axis_label_with_unit(treatment),
            fontsize=FONT_AXIS,
            fontweight="bold",
            fontfamily="Times New Roman",
        )

        ax.set_ylabel(
            axis_label_with_unit(outcome),
            fontsize=FONT_AXIS,
            fontweight="bold",
            fontfamily="Times New Roman",
        )

        format_axis(ax)

        plot_idx += 1

plt.subplots_adjust(left=0.055, right=0.99, top=0.965, bottom=0.075, wspace=0.33, hspace=0.38)
