from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from skbio import DistanceMatrix
from skbio.stats.distance import (
    permanova as skbio_permanova,
)
from skbio.stats.distance import (
    permdisp as skbio_permdisp,
)
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics.pairwise import pairwise_distances

from _preparation import (
    common_preparation,
    habitat_groups,
    rarefied_taxa_table,
    relative_abundances,
)
from _settings import (
    CROP_LABELS,
    CROPS,
    HABITAT_COLORS,
    HABITAT_LABELS,
    HABITATS,
    KINGDOMS,
    SEED,
    TAXONOMY,
    YEARS,
)
from _utils import latex_table, write_latex_tables

# Bray-Curtis is the standard dissimilarity for (relative) abundance data, so
# ordination runs on relative abundances directly -- no mCLR. A non-Euclidean
# metric also forces TSNE's exact method (Barnes-Hut only supports Euclidean).
METRIC = "braycurtis"


@dataclass
class OrdinationResult:
    type_label: str
    # Embedding rows = samples (indexed by EXPERIMENT_COLUMNS metadata), columns = ["x", "y"].
    embedding: pd.DataFrame
    perplexity: float
    kl_divergence: float
    trustworthiness: float


def _prepare_relative_abundances(
    type_label, taxonomy, years, habitats, beneficials, crops
):
    df_long = common_preparation(type_label, years, habitats, beneficials, crops)
    df_abs = rarefied_taxa_table(df_long, taxonomy)
    return relative_abundances(df_abs)


def _distance_matrix(df_relative):
    """
    Bray-Curtis distances of the relative abundances as a skbio DistanceMatrix.

    skbio validates that the matrix is symmetric and hollow, so floating-point
    asymmetry from pairwise_distances is averaged out and the diagonal zeroed.
    """
    distances = pairwise_distances(df_relative.values, metric=METRIC)
    distances = (distances + distances.T) / 2
    np.fill_diagonal(distances, 0.0)
    ids = [str(i) for i in range(len(df_relative))]
    return DistanceMatrix(distances, ids)


def permanova(df_relative, factor, permutations=999, seed=SEED):
    """
    PERMANOVA: does community composition differ across the groups of `factor`
    (an experimental factor in the sample index)?

    Runs on the full Bray-Curtis distances of the relative abundances -- the same
    dissimilarities the ordination visualizes, NOT the lossy 2D embedding.
    """
    grouping = df_relative.index.get_level_values(factor).to_numpy()
    return skbio_permanova(
        _distance_matrix(df_relative), grouping, permutations=permutations, seed=seed
    )


def permdisp(df_relative, factor, test="median", permutations=999, seed=SEED):
    """
    PERMDISP / betadisper: do the groups of `factor` differ in multivariate
    dispersion (spread around their centroid)?

    The companion to PERMANOVA: a significant PERMANOVA can stem from a centroid
    shift (location), unequal dispersion, or both. A non-significant PERMDISP
    supports reading the PERMANOVA result as a genuine location difference.
    Runs on the full Bray-Curtis distances of the relative abundances.
    """
    grouping = df_relative.index.get_level_values(factor).to_numpy()
    return skbio_permdisp(
        _distance_matrix(df_relative),
        grouping,
        test=test,
        permutations=permutations,
        seed=seed,
    )


def permanova_r2(result):
    """
    Share of the variation explained by the factor of a PERMANOVA `result`,
    from its pseudo-F: F = (R^2 / (g - 1)) / ((1 - R^2) / (n - g)).
    """
    f_stat = result["test statistic"]
    n, g = result["sample size"], result["number of groups"]
    return f_stat * (g - 1) / (f_stat * (g - 1) + (n - g))


def habitat_validation(df_relative):
    """
    PERMANOVA and PERMDISP of habitat in every year x crop [x beneficial] group
    with both habitats (see `habitat_groups`).
    """
    rows = []
    for group, metadata in habitat_groups(df_relative).groupby("Group"):
        df_group = df_relative.iloc[metadata.index]
        permanova_result = permanova(df_group, "Habitat")
        sizes = metadata["Habitat"].value_counts()
        rows.append(
            {
                "Group": group,
                **{
                    f"n {HABITAT_LABELS[habitat]}": sizes[habitat]
                    for habitat in HABITATS
                },
                "R^2": permanova_r2(permanova_result),
                "p PERMANOVA": permanova_result["p-value"],
                "p PERMDISP": permdisp(df_group, "Habitat", test="centroid")["p-value"],
            }
        )
    return pd.DataFrame(rows)


def latex_validation(validation):
    """LaTeX table of `habitat_validation` for all kingdoms."""
    table = validation.rename(columns={"R^2": "$R^2$"})
    return latex_table(
        [table[table["Kingdom"] == type_label] for type_label in KINGDOMS],
        "ordination_validation",
        "Habitat effect in all groups with both habitats: PERMANOVA and PERMDISP "
        "of habitat on Bray--Curtis distances~(999~permutations), with all "
        "samples of a kingdom rarefied together. n: number of samples; $R^2$: "
        "share of the variation explained by habitat; FS: field soil; RH: "
        "rhizosphere; BMs: beneficial microbial consortium.",
        {
            "n FS": "{:d}",
            "n RH": "{:d}",
            "$R^2$": "{:.2f}",
            "p PERMANOVA": "{:.3f}",
            "p PERMDISP": "{:.3f}",
        },
    )


def _tsne(df_relative, perplexity):
    tsne = TSNE(
        metric=METRIC,
        n_components=2,
        method="exact",
        perplexity=perplexity,
        n_jobs=-1,
        random_state=SEED,
    )
    embedding = tsne.fit_transform(df_relative)
    trust = trustworthiness(df_relative, embedding, metric=METRIC)
    return embedding, tsne.kl_divergence_, trust


def scan_perplexity(df_relative, step=5):
    """
    Compute t-SNE quality metrics across a range of perplexity values to help
    choose one. Returns a DataFrame indexed by perplexity with the KL divergence
    and trustworthiness of each embedding (perplexity must stay below the sample
    count, so the range tops out there).
    """
    n_samples = df_relative.shape[0]
    print(f"Scanning perplexity over {n_samples} samples...")

    rows = []
    for perplexity in range(step, n_samples, step):
        _, kl_divergence, trust = _tsne(df_relative, perplexity)
        rows.append(
            {
                "perplexity": perplexity,
                "kl_divergence": kl_divergence,
                "trustworthiness": trust,
            }
        )
    return pd.DataFrame(rows).set_index("perplexity")


def ordination(type_label, df_relative, perplexity):
    """
    Compute a 2D t-SNE ordination of community composition (Bray-Curtis on
    relative abundances). The returned embedding keeps the per-sample metadata
    index, so it can be coloured/marked by any experimental factor afterwards.
    """
    print(f"Learning manifold over {df_relative.shape[0]} samples...")
    embedding, kl_divergence, trust = _tsne(df_relative, perplexity)
    embedding_df = pd.DataFrame(embedding, columns=["x", "y"], index=df_relative.index)
    print(f"KL divergence: {kl_divergence:.4f}, trustworthiness: {trust:.4f}")

    return OrdinationResult(
        type_label=type_label,
        embedding=embedding_df,
        perplexity=perplexity,
        kl_divergence=kl_divergence,
        trustworthiness=trust,
    )


def plot_perplexity_scan_multi(scans, path="FigS1_perplexity_combined.png"):
    """
    Plot KL divergence and trustworthiness against perplexity for multiple type labels.
    `scans` is a dictionary: {'Bacteria': scan_df, 'Fungi': scan_df}
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    labels = ["A", "C", "B", "D"]
    label_idx = 0

    for col_idx, (type_label, scan) in enumerate(scans.items()):
        max_trust_idx = scan["trustworthiness"].idxmax()
        max_trust_val = scan["trustworthiness"].max()

        kl_at_max_trust = scan.loc[max_trust_idx, "kl_divergence"]

        axes[0, col_idx].plot(scan.index, scan["trustworthiness"])
        axes[0, col_idx].set_title(f"{type_label}: Trustworthiness")
        axes[0, col_idx].set_ylabel("trustworthiness")
        axes[0, col_idx].grid(True)

        axes[0, col_idx].scatter(
            max_trust_idx, max_trust_val, color="red", s=100, zorder=5, label="Maximum"
        )
        axes[0, col_idx].legend()

        axes[1, col_idx].plot(scan.index, scan["kl_divergence"])
        axes[1, col_idx].set_title(f"{type_label}: KL Divergence")
        axes[1, col_idx].set_xlabel("perplexity")
        axes[1, col_idx].set_ylabel(r"$D_{KL}$")
        axes[1, col_idx].grid(True)

        axes[1, col_idx].scatter(
            max_trust_idx,
            kl_at_max_trust,
            color="red",
            s=100,
            zorder=5,
            label="Selected Perplexity",
        )
        axes[1, col_idx].legend()

        axes[0, col_idx].text(
            0.05,
            0.95,
            labels[label_idx],
            transform=axes[0, col_idx].transAxes,
            fontsize=16,
            fontweight="bold",
            va="top",
        )
        label_idx += 1

        axes[1, col_idx].text(
            0.05,
            0.95,
            labels[label_idx],
            transform=axes[1, col_idx].transAxes,
            fontsize=16,
            fontweight="bold",
            va="top",
        )
        label_idx += 1

    fig.tight_layout()
    fig.savefig(path)
    return fig


def plot_ordination_multi(
    results, stats, color_by, marker_by=None, path="Fig1_ordination_combined.png"
):
    """
    Scatter the t-SNE embedding for multiple type labels side by side.
    `results` is a dictionary: {'Bacteria': result_obj, 'Fungi': result_obj}
    `stats` is a dictionary: {'Bacteria': (permanova_res, permdisp_res), ...}
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # One color per `color_by` and one marker per `marker_by` category, used for
    # both the points and the legend.
    def categories(level):
        return sorted(
            {
                c
                for r in results.values()
                for c in r.embedding.index.get_level_values(level)
            }
        )

    colors = list(HABITAT_COLORS.values())
    markers = ["o", "^"]
    color_map = {
        c: HABITAT_COLORS.get(c, colors[i % len(colors)])
        for i, c in enumerate(categories(color_by))
    }
    marker_map = (
        {}
        if marker_by is None
        else {m: markers[i % len(markers)] for i, m in enumerate(categories(marker_by))}
    )
    abbreviations = {**HABITAT_LABELS, **CROP_LABELS}

    for ax, (type_label, result) in zip(axes, results.items()):
        x = result.embedding["x"].to_numpy()
        y = result.embedding["y"].to_numpy()
        color_values = result.embedding.index.get_level_values(color_by)

        perm_res, disp_res = stats[type_label]
        p_val_perm = perm_res["p-value"]
        r2_perm = permanova_r2(perm_res)
        p_val_disp = disp_res["p-value"]

        perm_str = "p < 0.001" if p_val_perm < 0.001 else f"p = {p_val_perm:.3f}"
        disp_str = "p < 0.001" if p_val_disp < 0.001 else f"p = {p_val_disp:.3f}"

        stat_text = (
            f"PERMANOVA: $R^2$ = {r2_perm:.2f}, {perm_str}\nPERMDISP:  {disp_str}"
        )

        ax.set_title(
            f"{type_label}\n"
            f"(n={len(x)}, perplexity={result.perplexity}, $D_{{KL}}$={result.kl_divergence:.4f}, trust={result.trustworthiness:.4f})"
        )
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")

        ax.text(
            0.02,
            0.98,
            stat_text,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment="top",
            color="black",
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
        )

        marker_values = (
            None
            if marker_by is None
            else result.embedding.index.get_level_values(marker_by)
        )
        for color_category, color in color_map.items():
            for marker_category, marker in marker_map.items() or [(None, "o")]:
                mask = color_values == color_category
                if marker_values is not None:
                    mask &= marker_values == marker_category
                ax.scatter(x[mask], y[mask], marker=marker, color=color)

    def header(text):
        return Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label=text,
            markerfacecolor="none",
            markersize=0,
        )

    legend_elements = [header(color_by)] + [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=color,
            markersize=10,
            label=abbreviations.get(category, category),
        )
        for category, color in color_map.items()
    ]
    if marker_map:
        legend_elements += [header(marker_by)] + [
            Line2D(
                [0],
                [0],
                marker=marker,
                color="black",
                markerfacecolor="black",
                markersize=10,
                linestyle="none",
                label=abbreviations.get(category, category),
            )
            for category, marker in marker_map.items()
        ]

    fig.legend(handles=legend_elements, loc="center left", bbox_to_anchor=(1.0, 0.5))

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    return fig


def main():
    print("--------------")
    print("| ORDINATION |")
    print("--------------")

    # Prepare (and rarefy) once per kingdom; scan, map and statistics all use
    # these same relative abundances.
    prepared = {
        type_label: _prepare_relative_abundances(
            type_label,
            TAXONOMY,
            years=YEARS,
            habitats=None,
            beneficials=None,
            crops=CROPS,
        )
        for type_label in KINGDOMS
    }

    all_scans = {}
    all_results = {}
    all_stats = {}

    for type_label in KINGDOMS:
        print(f"Scanning perplexity for {type_label}...")
        scan = scan_perplexity(prepared[type_label])
        all_scans[type_label] = scan

    plot_perplexity_scan_multi(all_scans, path="FigS1_perplexity_combined.png")

    optimal_perplexities = {}
    for type_label, scan in all_scans.items():
        best_perp = scan["trustworthiness"].idxmax()
        optimal_perplexities[type_label] = best_perp

    for type_label in KINGDOMS:
        current_perplexity = optimal_perplexities[type_label]

        print(
            f"Calculating Ordination for {type_label} with perplexity={current_perplexity}..."
        )

        result = ordination(
            type_label, prepared[type_label], perplexity=current_perplexity
        )

        result.embedding.to_csv(f"ordination_{type_label}.csv")
        all_results[type_label] = result

        all_stats[type_label] = (
            permanova(prepared[type_label], "Habitat"),
            permdisp(prepared[type_label], "Habitat", test="centroid"),
        )

    plot_ordination_multi(
        all_results, all_stats, "Habitat", "Crop", path="Fig1_ordination_combined.png"
    )

    # Validation: habitat effect in every group with both habitats, with all
    # samples rarefied together as in the machine-learning analyses.
    validations = []
    for type_label in KINGDOMS:
        df_relative = relative_abundances(
            rarefied_taxa_table(common_preparation(type_label), TAXONOMY)
        )
        validation = habitat_validation(df_relative)
        validation.insert(0, "Kingdom", type_label)
        validations.append(validation)
    validation = pd.concat(validations)
    validation.to_csv("ordination_validation.csv", index=False)
    write_latex_tables({"ordination_validation": latex_validation(validation)})
    print(validation.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
