plt.rcParams["font.family"] = "serif"

plt.rcParams["font.serif"] = ["Times New Roman"]

plt.rcParams["mathtext.fontset"] = "custom"

plt.rcParams["mathtext.rm"] = "Times New Roman"

plt.rcParams["mathtext.it"] = "Times New Roman:italic"

plt.rcParams["mathtext.bf"] = "Times New Roman:bold"

plt.rcParams["axes.unicode_minus"] = False

treatment_cols = ["Temp", "ER", "S/B"]

outcome_cols = ["LHV", "H2", "CO", "CO2", "CH4"]

display_name = {
    "Temp": "Temp",
    "ER": "ER",
    "S/B": "S/B",
    "LHV": "LHV",
    "H2": r"H$_2$",
    "CO": "CO",
    "CO2": r"CO$_2$",
    "CH4": r"CH$_4$",
}

unit_dict = {
    "Temp": "°C",
    "ER": "",
    "S/B": "",
    "LHV": "MJ/kg",
    "H2": "vol.%",
    "CO": "vol.%",
    "CO2": "vol.%",
    "CH4": "vol.%",
}

subplot_letters = [f"({chr(97 + i)})" for i in range(15)]

FONT_AXIS = 16

FONT_TICK = 16

FONT_PANEL = 16


def density_scatter(ax, x, y):
    """
    Blue density scatter similar to the reference figure.
    No colorbar is added.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    x_range = max(x.max() - x.min(), 1e-8)
    y_range = max(y.max() - y.min(), 1e-8)

    rng = np.random.RandomState(42)

    # Tiny jitter is only used for KDE calculation and visual density spreading
    x_plot = x + rng.normal(0, x_range * 0.002, size=len(x))
    y_plot = y + rng.normal(0, y_range * 0.002, size=len(y))

    try:
        xy = np.vstack([x_plot, y_plot])
        z = density_values(xy)

        idx = z.argsort()
        x_plot = x_plot[idx]
        y_plot = y_plot[idx]
        z = z[idx]

        ax.scatter(
            x_plot, y_plot, c=z, cmap="Blues", s=11, alpha=0.55, edgecolors="none", rasterized=True
        )

    except Exception:
        ax.scatter(x_plot, y_plot, color="#88A9F0", s=11, alpha=0.35, edgecolors="none", rasterized=True)


def add_smooth_trend(ax, x, y):
    """
    Red smooth trend line based on mean counterfactual prediction
    at each intervention value.
    """
    trend_df = pd.DataFrame({"x": x, "y": y})

    trend_df = trend_df.groupby("x", as_index=False)["y"].mean()
    trend_df = trend_df.sort_values("x")

    x_unique = trend_df["x"].values
    y_mean = trend_df["y"].values

    if len(x_unique) >= 4:
        x_smooth = np.linspace(x_unique.min(), x_unique.max(), 300)

        try:
            spline = make_interp_spline(x_unique, y_mean, k=min(3, len(x_unique) - 1))
            y_smooth = spline(x_smooth)

        except Exception:
            y_smooth = np.interp(x_smooth, x_unique, y_mean)

    else:
        x_smooth = x_unique
        y_smooth = y_mean

    ax.plot(x_smooth, y_smooth, color="red", linewidth=2.0, solid_capstyle="round", zorder=5)


def format_axis(ax):
    """
    Match the clean reference style.
    """
    ax.set_facecolor("white")

    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
        spine.set_color("#777777")

    ax.tick_params(
        axis="both", labelsize=FONT_TICK, direction="out", length=3.5, width=0.9, colors="black"
    )

    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontfamily("Times New Roman")
        tick.set_fontweight("bold")

    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))

    ax.grid(False)


def axis_label_with_unit(var):
    unit = unit_dict[var]

    if unit == "":
        return display_name[var]
    else:
        return f"{display_name[var]} ({unit})"
