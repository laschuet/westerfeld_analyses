"""
Coupling of the rhizosphere to the field soil: how closely does the rhizosphere
community follow the field soil of the same plot, and does this differ between
fungi and bacteria?

Field soil and rhizosphere samples of the same plots (all years and crops with
both habitats) are paired. Each rhizosphere genus is predicted from the paired
field soil sample, by the same genus (linear regression) and by the whole field
soil community (multi-output random forest), with leave-one-block-out
cross-validation. All samples are rarefied together; genera present in at least
MIN_PREVALENCE of the samples of both habitats are used, mCLR-transformed.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from scipy.stats import false_discovery_control, spearmanr
from sklearn.ensemble import RandomForestRegressor

from _preparation import (
    PLOT_COLUMNS,
    common_preparation,
    filter_prevalence,
    low_phylum_flags,
    mclr,
    paired_samples,
    rarefy,
    relative_abundances,
    taxa_table,
)
from _settings import (
    FIGURE_STYLE,
    FIGURE_WIDTH,
    KINGDOM_COLORS,
    KINGDOM_MARKERS,
    KINGDOMS,
    LOW_PHYLUM,
    MIN_PREVALENCE,
    SEED,
    TAXONOMY,
)
from _utils import center, genus_name

N_TREES = 500
# Rarefaction draws of the checks at equal read depth and of the significant genera
N_DRAWS = 20
# Genera named per kingdom in the figure
N_LABELS = 3


def slope(x, y):
    # Per column of centered data
    return (x * y).sum(axis=0) / (x**2).sum(axis=0)


def paired_genera(df):
    """
    Genera present in both habitats (see MIN_PREVALENCE), mCLR-transformed, of the
    paired field soil and rhizosphere samples, and the plots with their levels.
    """
    fs_abundances, rh_abundances, plots = paired_samples(df)
    taxa = filter_prevalence(fs_abundances, MIN_PREVALENCE).columns.intersection(
        filter_prevalence(rh_abundances, MIN_PREVALENCE).columns
    )
    levels = {
        "group": plots["Group"].to_numpy(),
        "cell": (plots["Group"] + " " + plots["Treatment"]).to_numpy(),
    }
    return mclr(fs_abundances[taxa]), mclr(rh_abundances[taxa]), plots, levels


def folds(key, blocks):
    # Per block: training plots and the matrix that centers on their means
    for block in np.unique(blocks):
        train = blocks != block
        yield train, center(np.eye(len(key)), key, train)[0]


def same_genus(folds, field_soil, rhizosphere):
    # Out-of-sample R2 per genus, predicted from the same genus in the field soil
    sse, sse_baseline = 0, 0
    for train, centering in folds:
        rh_centered = centering @ rhizosphere
        fs_centered = centering @ field_soil
        prediction = fs_centered[~train] * slope(fs_centered[train], rh_centered[train])
        sse += ((rh_centered[~train] - prediction) ** 2).sum(axis=0)
        sse_baseline += (rh_centered[~train] ** 2).sum(axis=0)
    return 1 - sse / sse_baseline


def within_block_folds(key, plots):
    # As `folds`, but the matrix removes the means of `key` and of the blocks in each
    # group, so that only the differences between plots of the same block are left
    means = np.hstack(
        [
            pd.get_dummies(labels).to_numpy(dtype=float)
            for labels in (key, plots["Group"] + plots["Block"])
        ]
    )
    centering = np.eye(len(key)) - means @ np.linalg.pinv(means)
    for block in np.unique(plots["Block"]):
        yield (plots["Block"] != block).to_numpy(), centering


def exchangeable(plots, level):
    # Rows (beneficials x plots) of the plots that swap field soil samples.
    # Grain maize has two plots per treatment and block, which only swap
    # within the block. Samples with and without BMs of a plot stay together.
    columns = ["Experimental_Year", "Crop", "Swap_Block"]
    if level == "cell":
        columns.append("Treatment")
    within_block = (plots["Crop"] == "Grain maize") | (level == "block")
    swap_block = plots["Block"].where(within_block, "")
    for _, members in plots.assign(Swap_Block=swap_block).groupby(columns):
        rows = members.sort_values(["Beneficial", "Treatment", "Replicate"]).index
        yield rows.to_numpy().reshape(members["Beneficial"].nunique(), -1)


def same_genus_test(
    field_soil, rhizosphere, plots, levels, level, rng, n_permutations=9999
):
    """
    `same_genus` at one level and its permutation test: the field soil samples are
    permuted between plots (see `exchangeable`). `p` is the share of permutations
    with an R2 at least as high as observed, `q` its Benjamini-Hochberg correction
    for the number of genera, `null` the median R2 of the permutations, and `slope`
    the slope over all plots.
    """
    if level == "block":
        level_folds = list(within_block_folds(levels["cell"], plots))
        centering = level_folds[0][1]
        # The treatment means must not move with the permuted samples
        field_soil = centering @ field_soil
    else:
        level_folds = list(folds(levels[level], plots["Block"].to_numpy()))
        every = np.full(len(plots), True)
        centering = center(np.eye(len(plots)), levels[level], every)[0]
    observed = same_genus(level_folds, field_soil, rhizosphere)
    swaps = list(exchangeable(plots, level))
    null = np.empty((n_permutations, len(observed)))
    for permutation in null:
        order = np.arange(len(plots))
        for rows in swaps:
            order[rows] = rows[:, rng.permutation(rows.shape[1])]
        permutation[:] = same_genus(level_folds, field_soil[order], rhizosphere)
    p_values = (1 + (null >= observed).sum(axis=0)) / (1 + n_permutations)
    return {
        "same_genus": observed,
        "slope": slope(centering @ field_soil, centering @ rhizosphere),
        "null": np.median(null, axis=0),
        "p": p_values,
        "q": false_discovery_control(p_values),
    }


def coupling(df):
    """
    Predict each rhizosphere genus from the field soil sample of the same plot.

    Three levels: within year x crop (`group`), within year x crop x treatment
    (`cell`, only the plot-to-plot variation between and within blocks is left),
    and within treatments and blocks (`block`, no differences between blocks).
    Leave-one-block-out cross-validation; R2 is relative to predicting the
    mean of the level (`group` and `cell`: training mean).

    Models: `same_genus` (linear regression on the same genus in the field soil,
    see `same_genus_test`) and, for `group` and `cell`, `community` (random forest
    on all field soil genera). Only a positive slope means that a genus follows
    the field soil.
    """
    field_soil, rhizosphere, plots, levels = paired_genera(df)
    taxa = field_soil.columns
    field_soil, rhizosphere = field_soil.to_numpy(), rhizosphere.to_numpy()
    blocks = plots["Block"].to_numpy()
    rng = np.random.default_rng(SEED)

    def community(key):
        sse, sse_baseline = np.zeros(len(taxa)), np.zeros(len(taxa))
        for block in np.unique(blocks):
            train, test = blocks != block, blocks == block
            rh_centered, _ = center(rhizosphere, key, train)
            fs_centered, _ = center(field_soil, key, train)
            model = RandomForestRegressor(
                n_estimators=N_TREES,
                min_samples_leaf=3,
                max_features=0.33,
                random_state=SEED,
                n_jobs=-1,
            )
            prediction = model.fit(fs_centered[train], rh_centered[train]).predict(
                fs_centered[test]
            )
            sse += ((rh_centered[test] - prediction) ** 2).sum(axis=0)
            sse_baseline += (rh_centered[test] ** 2).sum(axis=0)
        return 1 - sse / sse_baseline

    result = pd.DataFrame(index=taxa)
    for level in ("group", "cell", "block"):
        test = same_genus_test(field_soil, rhizosphere, plots, levels, level, rng)
        for name, values in test.items():
            result[f"{name}_{level}"] = values
        if level in levels:
            result[f"community_{level}"] = community(levels[level])
    # Rhizosphere enrichment: mean paired difference RH - FS (mCLR)
    result["rh_enrichment"] = (rhizosphere - field_soil).mean(axis=0)
    result["rh_prevalence"] = (rhizosphere > 0).mean(axis=0)
    return result.sort_values("same_genus_cell", ascending=False), len(plots)


def same_genus_summary(df):
    # Per level: median and upper tail of the `same_genus` R2
    field_soil, rhizosphere, plots, levels = paired_genera(df)
    for level, key in levels.items():
        r2 = same_genus(
            folds(key, plots["Block"].to_numpy()),
            field_soil.to_numpy(),
            rhizosphere.to_numpy(),
        )
        yield {
            "Level": level,
            "Plots": len(plots),
            "Genera": len(r2),
            "Median R2": np.median(r2),
            "90th percentile R2": np.quantile(r2, 0.9),
        }


def equal_depth(counts):
    """
    `same_genus` with both kingdoms at the read depth of the shallower one
    (`counts`: {kingdom: absolute abundances}), N_DRAWS times with different
    rarefaction seeds. One row per kingdom, level, and draw.
    """
    depth = min(rarefy(table).sum(axis=1).min() for table in counts.values())
    return pd.DataFrame(
        {"Kingdom": kingdom, "Seed": seed, "Reads": depth, **row}
        for kingdom, table in counts.items()
        for seed in range(N_DRAWS)
        for row in same_genus_summary(relative_abundances(rarefy(table, seed, depth)))
    )


def significant_draws(counts):
    """
    Repeat the test within treatments for N_DRAWS rarefactions (seeds 0 to
    N_DRAWS - 1) of the absolute abundances `counts`. One row per draw and
    significant genus with a positive slope.
    """
    rng = np.random.default_rng(SEED)
    significant = []
    for seed in range(N_DRAWS):
        field_soil, rhizosphere, plots, levels = paired_genera(
            relative_abundances(rarefy(counts, seed))
        )
        test = same_genus_test(
            field_soil.to_numpy(), rhizosphere.to_numpy(), plots, levels, "cell", rng
        )
        found = field_soil.columns[(test["q"] < 0.05) & (test["slope"] > 0)]
        significant += [(seed, genus) for genus in found]
    return pd.DataFrame(significant, columns=["Seed", TAXONOMY])


def without_single_block_cells(df):
    # Treatments left in one block have no training plots when it is held out
    _, _, plots = paired_samples(df)
    n_blocks = plots.groupby(["Group", "Treatment"])["Block"].transform("nunique")
    kept = pd.MultiIndex.from_frame(plots.loc[n_blocks > 1, PLOT_COLUMNS])
    return df[pd.MultiIndex.from_frame(df.index.to_frame()[PLOT_COLUMNS]).isin(kept)]


def low_phylum_check(bacteria, abundances):
    """
    `same_genus` without the plots in which only one of the two bacterial samples
    has a low share of the phylum in LOW_PHYLUM (and without treatments that are
    then left in one block), and without the genera of this phylum. `bacteria` is
    the long table, `abundances` the relative abundances per kingdom. One row per
    kingdom, data set, and level.
    """
    phylum, _ = LOW_PHYLUM["Bacteria"]
    n_flags = low_phylum_flags(bacteria, "Bacteria").groupby(PLOT_COLUMNS).nunique()
    mismatched = n_flags.index[n_flags == 2]
    genera = bacteria.loc[bacteria["Phylum"] == phylum, TAXONOMY].unique()

    data_sets = []
    for kingdom, df in abundances.items():
        plots = pd.MultiIndex.from_frame(df.index.to_frame()[PLOT_COLUMNS])
        data_sets += [
            (kingdom, "All plots", df),
            (
                kingdom,
                "Without mismatched plots",
                without_single_block_cells(df[~plots.isin(mismatched)]),
            ),
        ]
    data_sets.append(
        (
            "Bacteria",
            f"Without {phylum}",
            abundances["Bacteria"].drop(columns=genera, errors="ignore"),
        )
    )
    return pd.DataFrame(
        {"Kingdom": kingdom, "Data": name, **row}
        for kingdom, name, df in data_sets
        for row in same_genus_summary(df)
    )


def plot_coupling(results, path="coupling.pdf"):
    """
    One point per rhizosphere genus, with a box plot per kingdom, model, and
    level. Significant genera are opaque; the N_LABELS best of them within
    treatments are named. Values are clipped at -0.5.
    """
    columns = [
        ("same_genus", "group", "Same genus,\nwithin year $\\times$ crop"),
        (
            "community",
            "group",
            "Field soil community (RF),\nwithin year $\\times$ crop",
        ),
        ("same_genus", "cell", "Same genus,\nwithin treatment"),
        ("community", "cell", "Field soil community (RF),\nwithin treatment"),
    ]
    width = 0.36
    rng = np.random.default_rng(SEED)
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 0.5 * FIGURE_WIDTH))
    ax.axhline(0, color="0.5", linewidth=0.6)
    for kingdom_index, (kingdom, (kingdom_result, _)) in enumerate(results.items()):
        color = KINGDOM_COLORS[kingdom]
        marker = KINGDOM_MARKERS[kingdom]
        for column, (model, level, _) in enumerate(columns):
            r2 = kingdom_result[f"{model}_{level}"].clip(lower=-0.5)
            position = column + (kingdom_index - 0.5) * width
            x = position + rng.uniform(-0.38, 0.38, len(r2)) * width
            significant = np.full(len(r2), False)
            if model == "same_genus":
                significant = (kingdom_result[f"q_{level}"] < 0.05) & (
                    kingdom_result[f"slope_{level}"] > 0
                )
                ax.hlines(
                    kingdom_result[f"null_{level}"].median(),
                    position - 0.45 * width,
                    position + 0.45 * width,
                    colors="black",
                    linestyles=":",
                    linewidth=1.2,
                    zorder=4,
                )
            ax.scatter(
                x[~significant],
                r2[~significant],
                s=5,
                marker=marker,
                color=to_rgba(color, 0.35),
                linewidths=0,
            )
            ax.scatter(
                x[significant],
                r2[significant],
                s=9,
                marker=marker,
                color=color,
                edgecolors="black",
                linewidths=0.4,
                zorder=3,
            )
            ax.boxplot(
                r2,
                positions=[position],
                widths=width * 0.9,
                showfliers=False,
                showcaps=False,
                medianprops={"color": "black", "linewidth": 1.2},
                zorder=2,
            )
            if (model, level) == ("same_genus", "cell"):
                for genus in r2[significant].nlargest(N_LABELS).index:
                    ax.annotate(
                        genus_name(genus),
                        (x[r2.index.get_loc(genus)], r2[genus]),
                        xytext=(4, 0),
                        textcoords="offset points",
                        va="center",
                    )
    ax.set_xticks(range(len(columns)), [label for _, _, label in columns])
    ax.set_xlim(-0.5, len(columns) - 0.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Out-of-sample $R^2$ per rhizosphere genus")
    point = {"linestyle": "", "markersize": 3.5}
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=color,
                marker=KINGDOM_MARKERS[kingdom],
                markeredgewidth=0,
                label=kingdom,
                **point,
            )
            for kingdom, color in KINGDOM_COLORS.items()
        ]
        + [
            Line2D(
                [],
                [],
                color="0.7",
                marker="o",
                markeredgecolor="black",
                markeredgewidth=0.4,
                label="Significant ($q < 0.05$)",
                **point,
            ),
            Line2D(
                [],
                [],
                color="black",
                linestyle=":",
                linewidth=1.2,
                label="Median after permuting the plots",
            ),
        ],
        loc="outside lower center",
        ncols=len(KINGDOM_COLORS) + 2,
    )
    fig.savefig(path)
    plt.close(fig)


def main():
    print("------------")
    print("| COUPLING |")
    print("------------")

    plt.rcParams.update(FIGURE_STYLE)

    tables = {kingdom: common_preparation(kingdom) for kingdom in KINGDOMS}
    counts = {kingdom: taxa_table(tables[kingdom], TAXONOMY) for kingdom in KINGDOMS}
    abundances = {
        kingdom: relative_abundances(rarefy(counts[kingdom])) for kingdom in KINGDOMS
    }
    results = {}
    for kingdom in KINGDOMS:
        results[kingdom] = coupling(abundances[kingdom])
        kingdom_result, n_plots = results[kingdom]
        print(f"\n{kingdom}: {n_plots} paired plots, {len(kingdom_result)} genera")
        print("Median R2:")
        print(
            kingdom_result.filter(regex="same_genus|null|community")
            .median()
            .round(3)
            .to_string()
        )
        positive = kingdom_result.filter(regex="same_genus|community") > 0
        significant = kingdom_result.filter(regex="^[pq]_") < 0.05
        for level in ("group", "cell", "block"):
            follows = kingdom_result[f"slope_{level}"] > 0
            positive[f"same_genus_{level}"] &= follows
            significant[[f"p_{level}", f"q_{level}"]] &= follows.to_numpy()[:, None]
        print("Share of genera with R2 > 0 (same genus: and a positive slope):")
        print(positive.mean().round(3).to_string())
        print("Genera with p < 0.05 or corrected q < 0.05, and a positive slope:")
        print(significant.sum().to_string())
        print(kingdom_result.head(10).round(3).to_string())
        rho = spearmanr(
            kingdom_result["same_genus_group"], kingdom_result["rh_enrichment"]
        )[0]
        print(f"Spearman(coupling, RH enrichment) = {rho:.2f}")

        draws = significant_draws(counts[kingdom])
        kingdom_result["significant_draws"] = (
            draws[TAXONOMY].value_counts().reindex(kingdom_result.index, fill_value=0)
        )
        per_draw = draws["Seed"].value_counts().reindex(range(N_DRAWS), fill_value=0)
        print(f"Significant genera within treatments, {N_DRAWS} draws:")
        print(per_draw.agg(["min", "median", "max"]).to_string())
        reported = kingdom_result[significant["q_cell"]]
        print("Draws in which the significant genera above are significant:")
        print(reported["significant_draws"].to_string())

    depths = equal_depth(counts)
    print(f"\nSame genus at equal read depth, {N_DRAWS} draws:")
    print(
        depths.groupby(["Kingdom", "Level", "Reads"])[
            ["Genera", "Median R2", "90th percentile R2"]
        ]
        .agg(["min", "median", "max"])
        .round(3)
        .to_string()
    )

    low_phylum = low_phylum_check(tables["Bacteria"], abundances)
    print("\nSame genus without mismatched plots or the low phylum:")
    print(low_phylum.round(3).to_string(index=False))

    with pd.ExcelWriter("coupling.xlsx") as writer:
        for kingdom in KINGDOMS:
            results[kingdom][0].to_excel(writer, sheet_name=kingdom)
        depths.to_excel(writer, sheet_name="Equal depth", index=False)
        low_phylum.to_excel(writer, sheet_name="Low phylum", index=False)

    plot_coupling(results)


if __name__ == "__main__":
    main()
