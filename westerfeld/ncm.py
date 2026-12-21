from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy as sp
from lmfit import Model, Parameters
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from _preparation import (
    common_preparation,
    habitat_groups,
    rarefied_taxa_table,
    relative_abundances,
)
from _settings import (
    CROPS,
    FIGURE_STYLE,
    FIGURE_WIDTH,
    HABITAT_LABELS,
    HABITAT_NAMES,
    HABITATS,
    KINGDOMS,
    PREDICTION_COLORS,
    TAXONOMY,
    YEARS,
)
from _utils import latex_table, panel_labels, write_latex_tables

# NCM predictions of a genus, in the order of the figures and tables
PREDICTIONS = ["below", "neutral", "above"]


@dataclass
class NCMResult:
    type_label: str
    label: str
    x: np.ndarray
    y: np.ndarray
    taxa: np.ndarray
    best_fit: np.ndarray
    low_bound: np.ndarray
    high_bound: np.ndarray
    rsquared: float
    N: float
    m: float
    m_stderr: float

    @property
    def Nm(self):
        return self.N * self.m


def custom_beta_cdf(p, N, m):
    """
    Only integrate over theoretically detectable abundances.
    The smallest possible non-zero abundance in a sample with N reads is 1/N.
    """
    a = N * m * p
    b = N * m * (1.0 - p)
    return sp.stats.beta.cdf(1.0, a, b) - sp.stats.beta.cdf(1.0 / N, a, b)


def wilson_confidence_interval(p, n, alpha=0.05):
    """
    Wilson confidence interval for a binomial proportion p observed over n
    samples.
    """
    z = sp.stats.norm.ppf(1.0 - alpha / 2.0)
    denominator = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denominator
    half_width = (z / denominator) * np.sqrt(p * (1.0 - p) / n + z**2 / (4.0 * n**2))
    return center - half_width, center + half_width


def ncm(type_label, taxonomy, years=None, beneficials=None, crops=None):
    """
    Prepare the data of both habitats, rarefy them together and fit the NCM to
    each habitat (see `fit_ncm`). Both fits share one community size N, so
    their migration rates m (which depend on N) are comparable.
    """
    df_long = common_preparation(type_label, years, HABITATS, beneficials, crops)
    df_abs = rarefied_taxa_table(df_long, taxonomy)
    habitats = df_abs.index.get_level_values("Habitat")
    return [
        fit_ncm(type_label, habitat, df_abs[habitats == habitat])
        for habitat in HABITATS
    ]


def ncm_validation(type_label, taxonomy):
    """
    Fit the NCM to each habitat of every year x crop [x beneficial] group with
    both habitats (see `habitat_groups`). All samples are rarefied together, so
    all fits share one community size N.
    """
    df_long = common_preparation(type_label)
    df_abs = rarefied_taxa_table(df_long, taxonomy)
    summaries = []
    for (group, habitat), metadata in habitat_groups(df_abs).groupby(
        ["Group", "Habitat"]
    ):
        result = fit_ncm(type_label, habitat, df_abs.iloc[metadata.index])
        summary = ncm_results([result])
        summary.insert(0, "Samples", len(metadata))
        summary.insert(0, "Group", group)
        summaries.append(summary)
    summary = pd.concat(summaries).rename_axis("Habitat").reset_index()
    summary.insert(0, "Kingdom", type_label)
    return summary


def fit_ncm(type_label, label, df_abs):
    """
    Fit the NCM to a rarefied table of absolute abundances (rows = samples,
    columns = taxa), e.g., as returned by `rarefied_taxa_table`.
    """
    community_size = int(df_abs.sum(axis=1).min())
    print(f"Community size: {community_size}")
    df_rel_taxa_abundances = relative_abundances(df_abs)

    print("Computing mean relative abundances and occurrence frequencies...", end="")
    n_samples, _ = df_rel_taxa_abundances.shape  # n_samples x n_taxa
    taxa = df_rel_taxa_abundances.columns.to_numpy()
    mean_rel_taxa_abundances = df_rel_taxa_abundances.mean().to_numpy()
    occurrence_frequencies = (
        np.count_nonzero(df_rel_taxa_abundances, axis=0) / n_samples
    )

    mask = (mean_rel_taxa_abundances > 0) & (occurrence_frequencies > 0)
    taxa = taxa[mask]
    mean_rel_taxa_abundances = mean_rel_taxa_abundances[mask]
    occurrence_frequencies = occurrence_frequencies[mask]
    n_taxa = mask.sum()

    sorted_indices = np.argsort(mean_rel_taxa_abundances)
    x = mean_rel_taxa_abundances[sorted_indices]
    y = occurrence_frequencies[sorted_indices]
    taxa = taxa[sorted_indices]
    print("DONE")

    print(
        f"Fitting neutral community model (#samples={n_samples}, #taxa={n_taxa})...",
        end="",
    )
    model = Model(custom_beta_cdf)
    params = Parameters()
    params.add("N", value=community_size, vary=False)
    params.add("m", value=0.5, min=0.0, max=1.0)
    ncm_result = model.fit(y, params, p=x, verbose=True)
    print(ncm_result.fit_report())

    N = ncm_result.params["N"].value
    m = ncm_result.params["m"].value
    m_stderr = ncm_result.params["m"].stderr
    print("DONE")
    print(f"Nm: {N * m}")

    print("Computing confidence bounds...", end="")
    best_fit = ncm_result.best_fit

    low_bound, high_bound = wilson_confidence_interval(best_fit, n_samples)
    print("DONE")

    return NCMResult(
        type_label=type_label,
        label=label,
        x=x,
        y=y,
        taxa=taxa,
        best_fit=best_fit,
        low_bound=low_bound,
        high_bound=high_bound,
        rsquared=ncm_result.rsquared,
        N=N,
        m=m,
        m_stderr=np.nan if m_stderr is None else m_stderr,
    )


def plot_ncm(result, ax):
    """Draw a single NCM panel onto `ax`"""
    ax.set_xscale("log")
    ax.set_ylim(-0.03, 1.03)

    x, y = result.x, result.y
    ax.fill_between(x, result.low_bound, result.high_bound, color="0.88", lw=0)
    ax.plot(x, result.best_fit, color="black", linewidth=0.8)

    below = y < result.low_bound
    above = y > result.high_bound
    neutral = (y >= result.low_bound) & (y <= result.high_bound)
    for prediction, mask in (("neutral", neutral), ("below", below), ("above", above)):
        ax.scatter(
            x[mask], y[mask], s=2, color=PREDICTION_COLORS[prediction], linewidths=0
        )
    ax.text(
        0.97,
        0.05,
        f"$R^2 = {result.rsquared:.4f}$, $m = {result.m:.3f}$",
        transform=ax.transAxes,
        ha="right",
    )
    return ax


def plot_ncm_combined_grid(results_nested, path="Fig2_ncm.pdf"):
    """NCM fits of each kingdom (rows) and habitat (columns)"""
    fig, axs = plt.subplots(
        len(KINGDOMS),
        len(HABITATS),
        figsize=(FIGURE_WIDTH, 0.68 * FIGURE_WIDTH),
        sharex=True,
        sharey=True,
    )
    for row, type_label in enumerate(KINGDOMS):
        for column, habitat in enumerate(HABITATS):
            ax = axs[row, column]
            plot_ncm(
                next(r for r in results_nested[type_label] if r.label == habitat), ax
            )
            ax.set_title(f"{type_label}, {HABITAT_NAMES[habitat].lower()}")
    for ax in axs[:, 0]:
        ax.set_ylabel("Occurrence frequency")
    for ax in axs[-1, :]:
        ax.set_xlabel("Mean relative abundance")
    panel_labels(axs)

    def point(prediction, label):
        return Line2D(
            [],
            [],
            marker="o",
            markersize=3,
            linestyle="none",
            color=PREDICTION_COLORS[prediction],
            label=label,
        )

    fig.legend(
        handles=[
            Line2D([], [], color="black", linewidth=0.8, label="Prediction"),
            Patch(color="0.88", label="95\\% confidence interval"),
            point("neutral", "Neutral"),
            point("below", "Below prediction"),
            point("above", "Above prediction"),
        ],
        loc="outside lower center",
        ncols=5,
    )
    fig.savefig(path)
    return fig


def taxa_bounds(result):
    """
    Return taxa partitions as a single DataFrame.
    The returned DataFrame contains columns:
    `Taxa`, `Mean Relative Abundance`, `Occurrence Frequency`, `Prediction`, `Habitat`
    """
    y = result.y
    below_mask = y < result.low_bound
    above_mask = y > result.high_bound
    neutral_mask = (y >= result.low_bound) & (y <= result.high_bound)

    taxa_below = result.taxa[below_mask]
    taxa_above = result.taxa[above_mask]
    taxa_neutral = result.taxa[neutral_mask]

    habitat_code = HABITAT_LABELS.get(result.label, result.label)

    df_below = pd.DataFrame(
        {
            "Taxa": taxa_below,
            "Mean Relative Abundance": result.x[below_mask],
            "Occurrence Frequency": result.y[below_mask],
            "Prediction": "below",
            "Habitat": habitat_code,
            "Kingdom": result.type_label,
        }
    )

    df_above = pd.DataFrame(
        {
            "Taxa": taxa_above,
            "Mean Relative Abundance": result.x[above_mask],
            "Occurrence Frequency": result.y[above_mask],
            "Prediction": "above",
            "Habitat": habitat_code,
            "Kingdom": result.type_label,
        }
    )

    df_neutral = pd.DataFrame(
        {
            "Taxa": taxa_neutral,
            "Mean Relative Abundance": result.x[neutral_mask],
            "Occurrence Frequency": result.y[neutral_mask],
            "Prediction": "neutral",
            "Habitat": habitat_code,
            "Kingdom": result.type_label,
        }
    )

    df = pd.concat([df_below, df_above, df_neutral], ignore_index=True)
    return df


def ncm_results(results):
    """One row per result with the fit parameters and partition sizes."""
    rows = []
    for result in results:
        df_taxa = taxa_bounds(result)
        below = df_taxa[df_taxa["Prediction"] == "below"]
        above = df_taxa[df_taxa["Prediction"] == "above"]
        neutral = df_taxa[df_taxa["Prediction"] == "neutral"]
        n_taxa = len(result.taxa)
        rows.append(
            {
                "m": result.m,
                "m SE": result.m_stderr,
                # m is a probability, so the interval is clipped to [0, 1]
                "m 95% CI low": max(result.m - 1.96 * result.m_stderr, 0.0),
                "m 95% CI high": min(result.m + 1.96 * result.m_stderr, 1.0),
                "N": result.N,
                "Nm": result.Nm,
                "R^2": result.rsquared,
                "Below": len(below),
                "Above": len(above),
                "Neutral": len(neutral),
                "Neutral fraction": len(neutral) / n_taxa if n_taxa else float("nan"),
            }
        )
    return pd.DataFrame(rows, index=[result.label for result in results])


def compute_core_metrics(pivot, community_sizes):
    """Add ratio, fold change and category columns to the pivot table."""
    RA = pivot["Mean Relative Abundance"]

    pivot["FS_RA"] = RA["FS"]
    pivot["RH_RA"] = RA["RH"]

    ra_rh = pivot["RH_RA"]
    ra_fs = pivot["FS_RA"]

    if (
        community_sizes is None
        or "FS" not in community_sizes
        or "RH" not in community_sizes
    ):
        pivot["FC_RA"] = np.nan
    else:
        eps_ra_fs = 1.0 / community_sizes["FS"]
        eps_ra_rh = 1.0 / community_sizes["RH"]
        pivot["FC_RA"] = (ra_rh + eps_ra_rh) / (ra_fs + eps_ra_fs)

    pivot["log2FC_RA"] = np.log2(pivot["FC_RA"])

    return pivot


def classify(row):
    fs = row["Prediction"]["FS"]
    rh = row["Prediction"]["RH"]

    if fs == rh:
        return f"Consistently {fs.capitalize()}"
    if (fs == "above" and rh == "below") or (fs == "below" and rh == "above"):
        return "Opposite"
    if fs == "above" and rh == "neutral":
        return "FS Above"
    if fs == "below" and rh == "neutral":
        return "FS Below"
    if fs == "neutral" and rh == "above":
        return "RH Above"
    if fs == "neutral" and rh == "below":
        return "RH Below"
    return "Other"


def build_category_splits(pivot):
    pivot["Category"] = pivot.apply(classify, axis=1)
    return {
        cat: pivot[pivot["Category"] == cat]
        for cat in pivot["Category"].dropna().unique()
    }


def build_prediction_contingency(pivot):
    fs_pred = pivot["Prediction"]["FS"].fillna("neutral")
    rh_pred = pivot["Prediction"]["RH"].fillna("neutral")
    contingency = pd.crosstab(
        fs_pred,
        rh_pred,
        rownames=["FS"],
        colnames=["RH"],
        dropna=False,
    )
    return contingency.reindex(index=PREDICTIONS, columns=PREDICTIONS, fill_value=0)


def plot_combined_contingency(pivots, path="Fig3_contingency.pdf"):
    """
    Number of genera per NCM prediction in field soil (rows) and rhizosphere
    (columns), one panel per kingdom, shaded by habitat effect: none (same
    prediction), habitat effect (neutral in one habitat), strong (opposite).
    """
    effects = ["No habitat effect", "Habitat effect", "Strong habitat effect"]
    shades = ["0.93", "0.72", "0.35"]
    fig, axes = plt.subplots(
        1, len(pivots), figsize=(FIGURE_WIDTH, 0.34 * FIGURE_WIDTH)
    )
    for ax, (type_label, pivot) in zip(axes, pivots.items()):
        contingency = build_prediction_contingency(pivot)
        effect = np.array(
            [
                [
                    0 if fs == rh else 2 if "neutral" not in (fs, rh) else 1
                    for rh in PREDICTIONS
                ]
                for fs in PREDICTIONS
            ]
        )
        ax.imshow(effect, cmap=ListedColormap(shades), vmin=0, vmax=2)
        for (row, column), count in np.ndenumerate(contingency.to_numpy()):
            ax.text(
                column,
                row,
                count,
                ha="center",
                va="center",
                color="white" if effect[row, column] == 2 else "black",
            )
        ax.set_xticks(range(len(PREDICTIONS)), PREDICTIONS)
        ax.set_yticks(range(len(PREDICTIONS)), PREDICTIONS)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Rhizosphere")
        ax.set_ylabel("Field soil")
        ax.set_title(type_label)
    panel_labels(axes)
    fig.legend(
        handles=[
            Patch(facecolor=shade, edgecolor="0.6", label=effect)
            for effect, shade in zip(effects, shades)
        ],
        loc="outside lower center",
        ncols=len(effects),
    )
    fig.savefig(path)
    return fig


def latex_contingency(pivots):
    """LaTeX table of `build_prediction_contingency` for each kingdom."""
    columns = [f"RH {prediction}" for prediction in PREDICTIONS]
    blocks = [
        build_prediction_contingency(pivot)
        .set_axis(columns, axis=1)
        .rename_axis("FS")
        .reset_index()
        .assign(Kingdom=type_label)[["Kingdom", "FS", *columns]]
        for type_label, pivot in pivots.items()
    ]
    return latex_table(blocks, dict.fromkeys(columns, "{:d}"))


def export_report(pivot, categories, type_label):
    drop_columns = [
        "FS_RA",
        "RH_RA",
        "FS_Occ",
        "RH_Occ",
        "FC_RA",
        "FC_Occ",
    ]

    pivot_export = pivot.drop(columns=drop_columns, errors="ignore").reindex(
        pivot["log2FC_RA"].abs().sort_values(ascending=False).index
    )

    output_path = f"ncm_result_analysis_{type_label}.xlsx"
    with pd.ExcelWriter(output_path) as writer:
        pivot_export.to_excel(writer, sheet_name="All_taxa")

        for name, table in categories.items():
            table_export = table.drop(columns=drop_columns, errors="ignore").reindex(
                table["log2FC_RA"].abs().sort_values(ascending=False).index
            )
            sheet_name = name[:31]
            table_export.to_excel(writer, sheet_name=sheet_name)

    print(f"Report written: {output_path}")


TABLE_FORMATS = {"FS MRA": "{:.6f}", "RH MRA": "{:.6f}", "log2FC": "{:.2f}"}


def genus_table(pivot):
    """The NCM results of `pivot`, one row per genus, as in the paper's tables."""
    return (
        pd.DataFrame(
            {
                "FS MRA": pivot["FS_RA"],
                "RH MRA": pivot["RH_RA"],
                "FS Pred": pivot["Prediction"]["FS"],
                "RH Pred": pivot["Prediction"]["RH"],
                "log2FC": pivot["log2FC_RA"],
                "Category": pivot["Category"],
            }
        )
        .rename_axis("Genus")
        .reset_index()
    )


def latex_tables(pivots):
    """
    LaTeX code of the paper's NCM tables by label: per kingdom, the 10 genera
    with the lowest and the 10 with the highest log2FC, and the genera of both
    kingdoms with opposite predictions in the two habitats.
    """
    labels = {"Fungi": "ncm_topten_fun", "Bacteria": "ncm_topten_bac"}
    tables = {}
    for type_label, pivot in pivots.items():
        genera = genus_table(pivot).sort_values("log2FC")
        tables[labels[type_label]] = latex_table(
            [genera.head(10), genera.tail(10).iloc[::-1]], TABLE_FORMATS
        )

    opposite = pd.concat(
        genus_table(pivot).assign(Kingdom=type_label)
        for type_label, pivot in pivots.items()
    )
    opposite = opposite[opposite["Category"] == "Opposite"].sort_values(
        "log2FC", ascending=False
    )
    columns = ["Kingdom", "Genus", "FS MRA", "RH MRA", "FS Pred", "RH Pred", "log2FC"]
    tables["ncm_opposite"] = latex_table(
        [opposite[opposite["FS Pred"] == fs][columns] for fs in ("below", "above")],
        TABLE_FORMATS,
    )
    return tables


def latex_summary(summaries):
    """LaTeX table of the NCM fits (see `ncm_results`) of each kingdom."""
    blocks = [
        pd.DataFrame(
            {
                "Kingdom": type_label,
                "Habitat": summary.index.map(HABITAT_LABELS),
                "$N$": summary["N"],
                "$m$": summary["m"],
                "95% CI of $m$": [
                    f"{low:.3f}--{high:.3f}"
                    for low, high in zip(
                        summary["m 95% CI low"], summary["m 95% CI high"]
                    )
                ],
                "$R^2$": summary["R^2"],
                "Below": summary["Below"],
                "Neutral": summary["Neutral"],
                "Above": summary["Above"],
            }
        )
        for type_label, summary in summaries.items()
    ]
    return latex_table(
        blocks,
        {
            "$N$": "{:,.0f}",
            "$m$": "{:.3f}",
            "95% CI of $m$": "{}",
            "$R^2$": "{:.4f}",
            "Below": "{:d}",
            "Neutral": "{:d}",
            "Above": "{:d}",
        },
    )


def latex_validation(validation):
    """LaTeX table of `ncm_validation` for all kingdoms, one row per group."""
    by_habitat = {
        HABITAT_LABELS[habitat]: rows.set_index(["Kingdom", "Group"])
        for habitat, rows in validation.groupby("Habitat")
    }
    table = pd.DataFrame(
        {
            "n FS": by_habitat["FS"]["Samples"],
            "n RH": by_habitat["RH"]["Samples"],
            "$m$ FS": by_habitat["FS"]["m"],
            "$m$ RH": by_habitat["RH"]["m"],
            "$R^2$ FS": by_habitat["FS"]["R^2"],
            "$R^2$ RH": by_habitat["RH"]["R^2"],
        }
    ).reset_index()
    return latex_table(
        [table[table["Kingdom"] == type_label] for type_label in KINGDOMS],
        {
            "n FS": "{:d}",
            "n RH": "{:d}",
            "$m$ FS": "{:.3f}",
            "$m$ RH": "{:.3f}",
            "$R^2$ FS": "{:.2f}",
            "$R^2$ RH": "{:.2f}",
        },
    )


def main():
    print("---------------------------")
    print("| NEUTRAL COMMUNITY MODEL |")
    print("---------------------------")

    plt.rcParams.update(FIGURE_STYLE)

    all_results_nested = {}
    all_pivots = {}
    all_summaries = {}

    for type_label in KINGDOMS:
        print(f"\nProcessing Type: {type_label}")
        results = ncm(type_label, TAXONOMY, years=YEARS, crops=CROPS)

        all_results_nested[type_label] = results

        taxa_dfs = []
        for r in results:
            df_taxa = taxa_bounds(r)
            taxa_dfs.append(df_taxa)

        if taxa_dfs:
            df_all = pd.concat(taxa_dfs, ignore_index=True)

            taxa = df_all["Taxa"].unique()
            habitats_codes = list(HABITAT_LABELS.values())
            full = pd.DataFrame(
                [(t, h) for t in taxa for h in habitats_codes],
                columns=["Taxa", "Habitat"],
            )
            df_all = pd.merge(full, df_all, on=["Taxa", "Habitat"], how="left")

            # fill defaults
            df_all["Prediction"] = (
                df_all["Prediction"]
                .fillna("neutral")
                .astype(str)
                .str.strip()
                .replace({"": "neutral"})
            )
            if "Mean Relative Abundance" in df_all.columns:
                df_all["Mean Relative Abundance"] = df_all[
                    "Mean Relative Abundance"
                ].fillna(0)
            if "Occurrence Frequency" in df_all.columns:
                df_all["Occurrence Frequency"] = df_all["Occurrence Frequency"].fillna(
                    0
                )

            pivot = df_all.pivot_table(
                index="Taxa",
                columns="Habitat",
                values=[
                    "Mean Relative Abundance",
                    "Occurrence Frequency",
                    "Prediction",
                ],
                aggfunc="first",
            )

            community_sizes = {
                HABITAT_LABELS.get(r.label, r.label): int(r.N) for r in results
            }

            pivot = compute_core_metrics(pivot, community_sizes=community_sizes)
            categories = build_category_splits(pivot)

            all_pivots[type_label] = pivot

            export_report(pivot, categories, type_label)

        summary = ncm_results(results)
        summary.to_csv(f"ncm_summary_{type_label}.csv")
        all_summaries[type_label] = summary

    print("\nGenerating combined NCM plot...")
    plot_ncm_combined_grid(all_results_nested)

    print("\nGenerating combined contingency plot...")
    plot_combined_contingency(all_pivots)

    print("\nWriting the LaTeX tables...")
    write_latex_tables(
        latex_tables(all_pivots)
        | {
            "ncm_summary": latex_summary(all_summaries),
            "ncm_contingency": latex_contingency(all_pivots),
        }
    )

    print("\nValidation in all groups with both habitats...")
    validation = pd.concat(
        [ncm_validation(type_label, TAXONOMY) for type_label in KINGDOMS]
    )
    validation.to_csv("ncm_validation.csv", index=False)
    write_latex_tables({"ncm_validation": latex_validation(validation)})
    migration_rates = validation.pivot_table(
        index=["Kingdom", "Group"], columns="Habitat", values="m"
    )
    print(migration_rates.round(3).to_string())


if __name__ == "__main__":
    main()
