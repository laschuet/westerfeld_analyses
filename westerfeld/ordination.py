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
from skbio.stats.ordination import pcoa
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics.pairwise import pairwise_distances

from _preparation import (
    PLOT_COLUMNS,
    common_preparation,
    habitat_groups,
    rarefied_taxa_table,
    relative_abundances,
)
from _settings import (
    CROPS,
    FIGURE_STYLE,
    FIGURE_WIDTH,
    HABITAT_COLORS,
    HABITAT_FACES,
    HABITAT_LABELS,
    HABITAT_NAMES,
    HABITATS,
    KINGDOM_COLORS,
    KINGDOM_MARKERS,
    KINGDOMS,
    SEED,
    TAXONOMY,
    YEARS,
)
from _utils import latex_table, panel_labels, write_latex_tables

# Bray-Curtis is the standard dissimilarity for (relative) abundance data, so
# ordination runs on relative abundances directly -- no mCLR. A non-Euclidean
# metric also forces TSNE's exact method (Barnes-Hut only supports Euclidean).
METRIC = "braycurtis"


@dataclass
class OrdinationResult:
    type_label: str
    # Embedding rows = samples (indexed by EXPERIMENT_COLUMNS metadata), columns = ["x", "y"].
    embedding: pd.DataFrame
    axis_labels: tuple
    # t-SNE only
    perplexity: float | None = None
    kl_divergence: float | None = None
    trustworthiness: float | None = None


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


def _paired_test(test, df_relative, permutations, seed):
    """
    Test of habitat (`test`: test result for given habitat labels). The labels are
    only permuted within the plots, because the field soil and the rhizosphere
    sample of a plot are not independent. Samples without a partner keep theirs.
    """
    metadata = df_relative.index.to_frame(index=False)
    habitat = metadata["Habitat"].to_numpy()
    other = np.where(habitat == HABITATS[0], HABITATS[1], HABITATS[0])
    plots = metadata.groupby(PLOT_COLUMNS)["Habitat"]
    plot, paired = plots.ngroup().to_numpy(), (plots.transform("size") == 2).to_numpy()

    result = test(habitat)
    rng = np.random.default_rng(seed)
    exceeding = 0
    for _ in range(permutations):
        swapped = rng.integers(2, size=plot.max() + 1).astype(bool)[plot] & paired
        permuted = test(np.where(swapped, other, habitat))
        exceeding += permuted["test statistic"] >= result["test statistic"]
    result["p-value"] = (exceeding + 1) / (permutations + 1)
    result["number of permutations"] = permutations
    return result


def permanova(df_relative, permutations=999, seed=SEED):
    """
    PERMANOVA: does community composition differ between the habitats?

    Runs on the full Bray-Curtis distances of the relative abundances -- the same
    dissimilarities the ordination visualizes, NOT the lossy 2D embedding. See
    `_paired_test` for the permutations.
    """
    distances = _distance_matrix(df_relative)
    return _paired_test(
        lambda habitat: skbio_permanova(distances, habitat, permutations=0),
        df_relative,
        permutations,
        seed,
    )


def permdisp(df_relative, permutations=999, seed=SEED):
    """
    PERMDISP / betadisper: do the habitats differ in multivariate dispersion
    (spread around their centroid)?

    The companion to PERMANOVA: a significant PERMANOVA can stem from a centroid
    shift (location), unequal dispersion, or both. Runs on the principal
    coordinates of the full Bray-Curtis distances. See `_paired_test` for the
    permutations.
    """
    coordinates = pcoa(_distance_matrix(df_relative))
    return _paired_test(
        lambda habitat: skbio_permdisp(
            coordinates, habitat, test="centroid", permutations=0
        ),
        df_relative,
        permutations,
        seed,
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
        permanova_result = permanova(df_group)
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
                "p PERMDISP": permdisp(df_group)["p-value"],
            }
        )
    return pd.DataFrame(rows)


def latex_validation(validation):
    """LaTeX table of `habitat_validation` for all kingdoms."""
    table = validation.rename(
        columns={
            "n FS": "n|FS",
            "n RH": "n|RH",
            "R^2": "PERMANOVA|$R^2$",
            "p PERMANOVA": "PERMANOVA|$p$",
            "p PERMDISP": "PERMDISP|$p$",
        }
    )
    return latex_table(
        [table[table["Kingdom"] == type_label] for type_label in KINGDOMS],
        {
            "n|FS": "{:d}",
            "n|RH": "{:d}",
            "PERMANOVA|$R^2$": "{:.2f}",
            "PERMANOVA|$p$": "{:.3f}",
            "PERMDISP|$p$": "{:.3f}",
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
        axis_labels=("t-SNE 1", "t-SNE 2"),
        perplexity=perplexity,
        kl_divergence=kl_divergence,
        trustworthiness=trust,
    )


def principal_coordinates(type_label, df_relative):
    """
    First two principal coordinates (PCoA) of the Bray-Curtis distances, on which
    `permdisp` runs. Unlike in the t-SNE, distances between samples are to scale.
    """
    result = pcoa(_distance_matrix(df_relative))
    embedding = result.samples.iloc[:, :2].set_axis(["x", "y"], axis=1)
    return OrdinationResult(
        type_label=type_label,
        embedding=embedding.set_index(df_relative.index),
        axis_labels=tuple(
            rf"PCo {axis} ({100 * share:.1f}\%)"
            for axis, share in enumerate(result.proportion_explained.iloc[:2], 1)
        ),
    )


def plot_perplexity_scan_multi(scans, path="ordination_perplexity.pdf"):
    """
    Plot trustworthiness and KL divergence against perplexity, one column per
    kingdom (`scans`: {kingdom: scan}). The dotted line marks the perplexity
    with the highest trustworthiness, which the ordination uses.
    """
    fig, axes = plt.subplots(
        2, len(scans), figsize=(FIGURE_WIDTH, 0.55 * FIGURE_WIDTH), sharex=True
    )
    for column, (type_label, scan) in enumerate(scans.items()):
        for ax, metric in zip(axes[:, column], ("trustworthiness", "kl_divergence")):
            ax.plot(
                scan.index,
                scan[metric],
                color=KINGDOM_COLORS[type_label],
                marker=KINGDOM_MARKERS[type_label],
                markersize=2.5,
            )
            ax.axvline(scan["trustworthiness"].idxmax(), color="0.4", linestyle=":")
        axes[1, column].set_xlabel("Perplexity")
    axes[0, 0].set_ylabel("Trustworthiness")
    axes[1, 0].set_ylabel(r"$D_\mathrm{KL}$")
    panel_labels(axes, [*scans, *scans])
    fig.savefig(path)
    return fig


def plot_ordination_multi(
    results, color_by, marker_by=None, stats=None, path="ordination_tsne.pdf"
):
    """
    Scatter the t-SNE or PCoA embedding for multiple type labels side by side.
    `results` is a dictionary: {'Bacteria': result_obj, 'Fungi': result_obj}
    `stats` is None or a dictionary: {'Bacteria': (permanova_res, permdisp_res), ...}
    In the PCoA, a line links the samples of a plot.
    """
    fig, axes = plt.subplots(
        1, len(results), figsize=(FIGURE_WIDTH, 0.46 * FIGURE_WIDTH)
    )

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

    def p_value(p):
        return "$p < 0.001$" if p < 0.001 else f"$p = {p:.3f}$"

    for ax, (type_label, result) in zip(axes, results.items()):
        x = result.embedding["x"].to_numpy()
        y = result.embedding["y"].to_numpy()
        color_values = result.embedding.index.get_level_values(color_by)

        ax.set_xlabel(result.axis_labels[0])
        ax.set_ylabel(result.axis_labels[1])
        if result.perplexity is None:
            ax.set_aspect("equal", adjustable="datalim")
            for _, plot in result.embedding.groupby(level=PLOT_COLUMNS):
                ax.plot(plot["x"], plot["y"], color="0.8", linewidth=0.5, zorder=0)
        else:
            # t-SNE coordinates have no units
            ax.set_xticks([])
            ax.set_yticks([])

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
                ax.scatter(
                    x[mask],
                    y[mask],
                    s=14,
                    marker=marker,
                    color=HABITAT_FACES.get(color_category, color),
                    edgecolors=color,
                    linewidths=0.8,
                )

        if stats is not None:
            perm_res, disp_res = stats[type_label]
            # As a legend without handles, placed where no points are
            ax.legend(
                [Line2D([], [], linestyle="none")] * 2,
                [
                    f"PERMANOVA: $R^2 = {permanova_r2(perm_res):.2f}$, "
                    + p_value(perm_res["p-value"]),
                    f"PERMDISP: {p_value(disp_res['p-value'])}",
                ],
                loc="best",
                handlelength=0,
                handletextpad=0,
            )

    def header(text):
        return Line2D([], [], linestyle="none", label=f"{text}:")

    def handle(marker, color, category):
        return Line2D(
            [],
            [],
            marker=marker,
            color=color,
            markerfacecolor=HABITAT_FACES.get(category, color),
            linestyle="none",
            markersize=4,
            label=HABITAT_NAMES.get(category, category),
        )

    legend_elements = [header(color_by)] + [
        handle("o", color, category) for category, color in color_map.items()
    ]
    if marker_map:
        legend_elements += [header(marker_by)] + [
            handle(marker, "black", category) for category, marker in marker_map.items()
        ]
    fig.legend(
        handles=legend_elements,
        loc="outside lower center",
        ncols=len(legend_elements),
        handletextpad=0.3,
        columnspacing=1.2,
    )
    panel_labels(axes, results)
    fig.savefig(path)
    return fig


def main():
    print("--------------")
    print("| ORDINATION |")
    print("--------------")

    plt.rcParams.update(FIGURE_STYLE)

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

    plot_perplexity_scan_multi(all_scans)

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
            permanova(prepared[type_label]),
            permdisp(prepared[type_label]),
        )

    plot_ordination_multi(all_results, "Habitat", "Crop", all_stats)
    plot_ordination_multi(
        {
            type_label: principal_coordinates(type_label, prepared[type_label])
            for type_label in KINGDOMS
        },
        "Habitat",
        "Crop",
        path="ordination_pcoa.pdf",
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
