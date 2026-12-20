from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy as sp
from lmfit import Model, Parameters

from _preparation import (
    common_preparation,
    habitat_groups,
    rarefied_taxa_table,
    relative_abundances,
)
from _settings import (
    CROPS,
    HABITAT_LABELS,
    HABITATS,
    KINGDOMS,
    TAXONOMY,
    YEARS,
)
from _utils import latex_table, write_latex_tables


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
    ax.set_title(f"{result.label} ($R^2 = {result.rsquared:.4f}$)")
    ax.set_xscale("log")
    ax.set_ylim(0, 1)

    x, y = result.x, result.y
    ax.plot(x, result.best_fit, color="#4169E1", linewidth=1)

    ax.plot(x, result.low_bound, color="#B0C4DE", linewidth=1, linestyle="--")
    ax.plot(x, result.high_bound, color="#B0C4DE", linewidth=1, linestyle="--")
    ax.fill_between(x, result.low_bound, result.high_bound, color="#B5BABB")

    below = y < result.low_bound
    above = y > result.high_bound
    neutral = (y >= result.low_bound) & (y <= result.high_bound)
    ax.scatter(x[below], y[below], color="#FF8C00", s=1, label="Below prediction")
    ax.scatter(x[above], y[above], color="#228B22", s=1, label="Above prediction")
    ax.scatter(x[neutral], y[neutral], color="#696969", s=1)

    return ax


def plot_ncm_combined_grid(results_nested, path="Fig2_ncm.png"):
    """
    Creates a 2x2 plot grid for Fungi and Bacteria.
    Top: Fungi, Bottom: Bacteria.
    Left: Field Soil, Right: Rhizosphere.
    """

    types_order = ["Fungi", "Bacteria"]
    habitats_order = ["Field_Soil", "Rhizosphere"]

    fig, axs = plt.subplots(
        2,
        2,
        figsize=(12, 10),
        sharex=True,
        sharey=True,
        layout="constrained",
    )

    panel_labels = ["A", "B", "C", "D"]

    label_idx = 0
    for row_idx, type_label in enumerate(types_order):
        results = results_nested.get(type_label, [])
        for col_idx, habitat_label in enumerate(habitats_order):
            res = next((r for r in results if r.label == habitat_label), None)

            ax = axs[row_idx, col_idx]

            if res:
                plot_ncm(res, ax=ax)
                ax.set_title("")  # No titel

                # Panel Label (A, B, C, D) in the top left corner
                ax.text(
                    0.02,
                    0.98,
                    panel_labels[label_idx],
                    transform=ax.transAxes,
                    fontsize=14,
                    fontweight="bold",
                    verticalalignment="top",
                    bbox={
                        "boxstyle": "round,pad=0.3",
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.8,
                    },
                )

                # R^2 value positioned slightly below the panel label
                text_str = f"$R^2 = {res.rsquared:.4f}$"
                ax.text(
                    0.05,
                    0.88,
                    text_str,
                    transform=ax.transAxes,
                    fontsize=10,
                    verticalalignment="top",
                    bbox={
                        "boxstyle": "round",
                        "facecolor": "white",
                        "alpha": 0.8,
                        "edgecolor": "none",
                    },
                )

                # Y-axis-Label only left
                if col_idx == 0:
                    ax.set_ylabel("Occurrence frequency")
                else:
                    ax.set_ylabel("")

                # X-axis-Label only below
                if row_idx == 1:
                    ax.set_xlabel("log(Mean relative abundance)")
                else:
                    ax.set_xlabel("")
            else:
                ax.text(0.5, 0.5, "No Data", ha="center")

            label_idx += 1

    # Row labels (Fungi / Bacteria)
    for ax, row_name in zip(axs[:, 0], types_order):
        ax.annotate(
            row_name,
            xy=(0, 0.5),
            xytext=(-ax.yaxis.labelpad - 5, 0),
            xycoords=ax.yaxis.label,
            textcoords="offset points",
            size="large",
            ha="right",
            va="center",
            rotation=90,
            fontweight="bold",
        )

    # Column labels (Field Soil / Rhizosphere)
    for ax, col_name in zip(axs[0, :], habitats_order):
        display_name = col_name.replace("_", " ")
        ax.annotate(
            display_name,
            xy=(0.5, 1),
            xytext=(0, 10),
            xycoords="axes fraction",
            textcoords="offset points",
            size="large",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    # Add legend only once (from the first plot)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right", markerscale=5)

    fig.savefig(path, dpi=300)
    print(f"Combined plot written: {path}")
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
    contingency = contingency.reindex(
        index=["above", "below", "neutral"],
        columns=["above", "below", "neutral"],
        fill_value=0,
    )
    return contingency


def plot_combined_contingency(
    pivot_fungi, pivot_bacteria, path="ncm_combined_contingency.png"
):
    """
    Creates a figure with two contingency tables stacked vertically.
    Top: Fungi (A), Bottom: Bacteria (B).
    """

    fig, axs = plt.subplots(2, 1, figsize=(10, 8))

    data = [(pivot_fungi, "Fungi", "A"), (pivot_bacteria, "Bacteria", "B")]

    for ax, (pivot, type_name, panel_label) in zip(axs, data):
        contingency = build_prediction_contingency(pivot)

        rows = contingency.index.tolist()
        cols = contingency.columns.tolist()
        cell_text = contingency.astype(int).values.tolist()

        cell_colors = []
        for fs_pred in rows:
            row_colors = []
            for rh_pred in cols:
                if fs_pred == rh_pred:
                    row_colors.append("#B5BABB")
                elif {fs_pred, rh_pred} == {"above", "below"}:
                    row_colors.append("#4169E1")
                else:
                    row_colors.append("#B0C4DE")
            cell_colors.append(row_colors)

        ax.axis("off")

        table = ax.table(
            cellText=cell_text,
            rowLabels=rows,
            colLabels=cols,
            cellColours=cell_colors,
            cellLoc="center",
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.2)

        # 1. Panel Label (A / B) in the top left corner of the axis
        ax.text(
            0.02,
            0.98,
            panel_label,
            transform=ax.transAxes,
            fontsize=14,
            fontweight="bold",
            verticalalignment="top",
        )

        # 2. Type label (Fungi / Bacteria) centered at the top
        ax.annotate(
            type_name,
            xy=(0.5, 1.02),
            xycoords="axes fraction",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )

        # 3. Rhizosphere (Above the table)
        ax.annotate(
            "Rhizosphere",
            xy=(0.5, 0.75),
            xycoords="axes fraction",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

        # 4. Field Soil (To the left of the table)
        ax.annotate(
            "Field Soil",
            xy=(-0.2, 0.5),
            xycoords="axes fraction",
            ha="right",
            va="center",
            fontsize=10,
            fontweight="bold",
            rotation=90,
        )

    plt.subplots_adjust(left=0.2, right=0.9, top=0.9, bottom=0.1, hspace=0.3)

    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Combined contingency plot written: {path}")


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


# Abbreviations in the captions of the paper's NCM tables
TABLE_ABBREVIATIONS = (
    "FS: Field soil, RH: Rhizosphere, MRA: Mean relative abundance, "
    "Pred: Prediction, log2FC: $log_{2}$ Fold Change"
)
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
    names = {
        "Fungi": ("ncm_topten_fun", "fungal"),
        "Bacteria": ("ncm_topten_bac", "bacterial"),
    }
    tables = {}
    for type_label, pivot in pivots.items():
        label, adjective = names[type_label]
        genera = genus_table(pivot).sort_values("log2FC")
        tables[label] = latex_table(
            [genera.head(10), genera.tail(10).iloc[::-1]],
            label,
            f"The top 10 most differentially abundant {adjective} taxa. "
            f"{TABLE_ABBREVIATIONS}",
            TABLE_FORMATS,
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
        "ncm_opposite",
        f"Taxa with strong habitat effect. {TABLE_ABBREVIATIONS}",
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
        "ncm_summary",
        "Neutral community model fits per kingdom and habitat. $N$: community "
        "size, \\ie{}, the rarefaction depth; $m$: immigration rate with its 95\\% "
        "confidence interval; $R^2$: goodness of fit; Below, Neutral, Above: "
        "number of genera whose occurrence frequency lies below, within, or above "
        "the 95\\% confidence interval of the prediction.",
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
    depths = validation.groupby("Kingdom")["N"].first()
    depths = "; ".join(
        f"{type_label.lower()}: {depths[type_label]:,.0f} reads"
        for type_label in KINGDOMS
    )
    return latex_table(
        [table[table["Kingdom"] == type_label] for type_label in KINGDOMS],
        "ncm_validation",
        "Neutral community model in all groups with both habitats. All samples "
        f"of a kingdom were rarefied together ({depths}). n: number of samples; "
        "$m$: immigration rate, with $m = 1$ as the upper bound of the fit; "
        "$R^2$: goodness of fit; FS: field soil; RH: rhizosphere; BMs: "
        "beneficial microbial consortium.",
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
    plot_ncm_combined_grid(all_results_nested, path="Fig2_ncm.png")

    print("\nGenerating combined contingency plot...")
    if "Fungi" in all_pivots and "Bacteria" in all_pivots:
        plot_combined_contingency(
            all_pivots["Fungi"], all_pivots["Bacteria"], path="Fig3_contingency.png"
        )

    print("\nWriting the LaTeX tables...")
    write_latex_tables(
        latex_tables(all_pivots) | {"ncm_summary": latex_summary(all_summaries)}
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
