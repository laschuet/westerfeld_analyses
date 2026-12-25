import io
from collections import Counter
from contextlib import redirect_stdout

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _preparation import (
    common_preparation,
    filter_prevalence,
    habitat_groups,
    mclr,
    rarefied_taxa_table,
    rarefy,
    relative_abundances,
    resolve_filter,
    taxa_table,
)
from _settings import (
    CROPS,
    FIGURE_STYLE,
    HABITAT_LABELS,
    HABITATS,
    KINGDOMS,
    TAXONOMY,
    YEARS,
)
from _utils import latex_table, write_latex_tables
from graph.comparison import (
    compare_graph_metrics,
    compare_graphs_pairwise,
    export_common_edges_to_excel,
    graph_edge_type_summary,
    graph_metrics,
    graph_node_type_summary,
    plot_common_only_detailed,
    plot_diff_grid,
    shared_edges,
)
from graph.creation import (
    CorrelationGraph,
)
from graph.niche import (
    ncm_niche_classification,
    niche_status_table,
    niche_summary,
    # plot_degree_shift_scatter_labeled_split,
    # plot_niche_consistency,
    # plot_niche_grid,
    # plot_niche_stability_and_degree_change,
    # plot_occurrence_vs_abundance_grid,
)
from ncm import fit_ncm

# Rarefaction draws of the stability check of the shared edges
N_DRAWS = 100


def _scale_block(df, mode):
    """
    Per-kingdom block scaling for the multi-kingdom merge.

    Modes:
      "none"   - off
      "zscore" - per-column standardization (mean 0, std 1)
      "center" - per-column centering (mean 0, variances preserved)
      "block"  - divide each column by the kingdom's average std
                 (between-kingdom variances equalized, within-kingdom ratios preserved)
    """
    if mode is None:
        return df
    if mode == "zscore":
        return (df - df.mean()) / df.std(ddof=0).replace(0, 1)
    if mode == "center":
        return df - df.mean()
    if mode == "block":
        scale = df.std(ddof=0).mean() or 1
        return df / scale
    raise ValueError(f"Unknown mode value: {mode}")


def _sanitize_sheet_name(name):
    invalid = "[]:*?/\\"
    sanitized = "".join("_" if ch in invalid else ch for ch in str(name))
    return sanitized[:31]


def _build_taxon_lookup(df_long, taxonomy, kingdom, habitat):
    taxon_names = (
        df_long[[taxonomy]]
        .drop_duplicates()
        .sort_values(by=taxonomy)[taxonomy]
        .astype(str)
    )
    lookup_index = [f"{kingdom}:{taxon}" for taxon in taxon_names]
    return pd.DataFrame(
        {
            "kingdom": kingdom,
            "taxon": taxon_names.values,
            "habitat": habitat,
        },
        index=lookup_index,
    )


def testable_edges(graphs):
    # Edges per graph whose taxa passed the prevalence filter in all graphs
    tested = set.intersection(*(set(graph.graph["data"].columns) for graph in graphs))
    return [sum(tested.issuperset(edge) for edge in graph.edges) for graph in graphs]


def export_cooccurrence_results(path, graphs, labels):
    graph_metrics_df = pd.DataFrame(
        [graph_metrics(graph) for graph in graphs], index=labels
    )
    graph_metrics_df["testable_edges"] = testable_edges(graphs)

    pairwise_metrics = {
        metric: compare_graphs_pairwise(graphs, labels, metric)
        for metric in (
            "nodes_iou",
            "edges_iou",
        )
    }
    edge_iou_sheets = {
        "Field_vs_Rhizo_Fungi-Fungi": compare_graphs_pairwise(
            graphs, labels, "edges_iou", pair_type="Fungi-Fungi"
        ),
        "Field_vs_Rhizo_Bacteria-Bacteria": compare_graphs_pairwise(
            graphs, labels, "edges_iou", pair_type="Bacteria-Bacteria"
        ),
        "Field_vs_Rhizo_Fungi-Bacteria": compare_graphs_pairwise(
            graphs, labels, "edges_iou", pair_type="Fungi-Bacteria"
        ),
    }
    node_iou_sheets = {
        "Field_vs_Rhizo_Fungi_nodes": compare_graphs_pairwise(
            graphs, labels, "nodes_iou", pair_type="Fungi"
        ),
        "Field_vs_Rhizo_Bacteria_nodes": compare_graphs_pairwise(
            graphs, labels, "nodes_iou", pair_type="Bacteria"
        ),
    }

    with pd.ExcelWriter(path) as writer:
        graph_metrics_df.to_excel(
            writer, sheet_name=_sanitize_sheet_name("Graph Metrics")
        )

        for graph, label in zip(graphs, labels):
            graph_edge_type_summary(graph).to_excel(
                writer,
                sheet_name=_sanitize_sheet_name(f"{label} Edge Summary"),
            )
            graph_node_type_summary(graph).to_excel(
                writer,
                sheet_name=_sanitize_sheet_name(f"{label} Node Summary"),
            )

            node_attrs = pd.DataFrame.from_dict(
                dict(graph.nodes(data=True)), orient="index"
            )
            if "generalist_or_specialist" in node_attrs.columns:
                node_attrs.to_excel(
                    writer,
                    sheet_name=_sanitize_sheet_name(f"{label} Niche Classification"),
                )
                niche_summary(graph).to_excel(
                    writer,
                    sheet_name=_sanitize_sheet_name(f"{label} Niche Summary"),
                )

        if len(graphs) == 2 and all("niche" in graph.graph for graph in graphs):
            niche_status_table(*graphs, labels).to_excel(
                writer, sheet_name="Niche Status"
            )

        for metric, df in pairwise_metrics.items():
            df.to_excel(writer, sheet_name=_sanitize_sheet_name(f"Pairwise {metric}"))

        for name, df in edge_iou_sheets.items():
            df.to_excel(writer, sheet_name=_sanitize_sheet_name(name))

        for name, df in node_iou_sheets.items():
            df.to_excel(writer, sheet_name=_sanitize_sheet_name(name))


def network_table(
    tables, min_prevalence, use_mclr=True, mclr_pseudocount=1, block_scale=None
):
    kingdom_frames = []
    for kingdom, df_abs in tables.items():
        df_rel = relative_abundances(df_abs)
        if min_prevalence is not None:
            df_rel = filter_prevalence(df_rel, min_prevalence)

        if use_mclr:
            df_rel = mclr(df_rel, pseudocount=mclr_pseudocount)

        df_rel = _scale_block(df_rel, block_scale)

        df_rel.columns = [f"{kingdom}:{taxon}" for taxon in df_rel.columns]
        kingdom_frames.append(df_rel)

    return pd.concat(kingdom_frames, axis=1, join="inner")


def cooccurrence(
    kingdoms,
    graph_creator,
    years=None,
    habitats=None,
    beneficials=None,
    crops=None,
    use_mclr=True,
    mclr_pseudocount=1,
    block_scale=None,
    annotate_niche=False,
):
    # `kingdoms` maps each kingdom to the taxonomy level to
    # aggregate it at, e.g. `{"Fungi": "Species", "Bacteria": "Genus"}`.
    # Per kingdom, both habitats are rarefied together (one depth for all
    # networks and NCM fits of a kingdom); the samples of `habitats` then form
    # the network table (see `network_table`).
    # Each graph creator sets its own prevalence filter via `min_prevalence`
    # (correlation: 0.5, Graphical Lasso: 0.8); None keeps every taxon.
    # `annotate_niche`: fit the NCM to each kingdom's rarefied table (the same
    # table the network is built from, before the prevalence filter) and
    # annotate the nodes with the generalist/specialist classification of this
    # habitat (see `graph.niche.ncm_niche_classification`). `habitats` must
    # then be a single habitat.
    tables = {}
    lookup_frames = []
    ncm_results = []
    for kingdom, taxonomy in kingdoms.items():
        df_long = common_preparation(kingdom, years, HABITATS, beneficials, crops)
        df_abs = rarefied_taxa_table(df_long, taxonomy)
        selected = resolve_filter(habitats, df_long, "Habitat")
        df_long = df_long[df_long["Habitat"].isin(selected)]
        df_abs = df_abs[df_abs.index.get_level_values("Habitat").isin(selected)]
        tables[kingdom] = df_abs
        if annotate_niche:
            ncm_results.append(fit_ncm(kingdom, habitats, df_abs))
            lookup_frames.append(
                _build_taxon_lookup(df_long, taxonomy, kingdom, habitats)
            )

    df_combined = network_table(
        tables,
        getattr(graph_creator, "min_prevalence", None),
        use_mclr,
        mclr_pseudocount,
        block_scale,
    )
    df_lookup = pd.concat(lookup_frames, axis=0) if annotate_niche else None
    niche = ncm_niche_classification(ncm_results) if annotate_niche else None

    return graph_creator.create_network(
        df_combined,
        df_lookup=df_lookup,
        niche=niche,
    )


def shared_edge_draws(kingdoms, graph_creator):
    """
    Repeat the networks of the main data for N_DRAWS rarefactions (seeds 0 to
    N_DRAWS - 1). Returns the number of draws in which each pair of taxa is
    linked with the same sign in both habitats (see `shared_edges`).
    """
    counts = {
        kingdom: taxa_table(
            common_preparation(kingdom, YEARS, HABITATS, crops=CROPS), taxonomy
        )
        for kingdom, taxonomy in kingdoms.items()
    }
    draws = Counter()
    for seed in range(N_DRAWS):
        with redirect_stdout(io.StringIO()):
            tables = {kingdom: rarefy(df, seed) for kingdom, df in counts.items()}
        signed_edges = []
        for habitat in HABITATS:
            habitat_tables = {
                kingdom: df[df.index.get_level_values("Habitat") == habitat]
                for kingdom, df in tables.items()
            }
            df = graph_creator.centered(
                network_table(habitat_tables, graph_creator.min_prevalence)
            )
            first, second, correlations = graph_creator.edges(df)
            signed_edges.append(
                {
                    (tuple(sorted(pair)), correlation > 0)
                    for *pair, correlation in zip(
                        df.columns[first], df.columns[second], correlations
                    )
                }
            )
        draws.update(pair for pair, _ in set.intersection(*signed_edges))
    return draws


def edge_replication(graphs, labels, kingdoms, graph_creator):
    """
    Do the edges of the main networks (`graphs`, one per habitat in `labels`)
    recur in independent samples? Independent are all groups with both
    habitats (see `habitat_groups`) outside the main data (YEARS x CROPS). All
    samples are rarefied together. Each group forms a network table as the main
    data (see `network_table`), centred like it (see
    `CorrelationGraph.centered`).

    An edge is replicated if its taxa correlate with the same sign and
    p < 0.05. Shared edges are in both `graphs` with the same sign (see
    `shared_edges`). The background is the same share for all other pairs of
    taxa, with the sign of their correlation in the main data. The columns
    `shared_*_both` count the shared edges tested and replicated in both
    habitats of a group.
    """
    tables = {}
    for kingdom, taxonomy in kingdoms.items():
        df_abs = rarefied_taxa_table(common_preparation(kingdom), taxonomy)
        metadata = habitat_groups(df_abs)
        in_main_data = metadata["Experimental_Year"].isin(np.atleast_1d(YEARS)) & (
            metadata["Crop"].isin(CROPS)
        )
        metadata = metadata[~in_main_data]
        group = pd.Index(metadata["Group"].to_numpy(), name="Group")
        tables[kingdom] = df_abs.iloc[metadata.index].set_index(group, append=True)

    edge_sets = [{frozenset(edge) for edge in graph.edges} for graph in graphs]
    shared = {frozenset(edge) for edge in shared_edges(*graphs)}

    rows = []
    shared_by_group = {}
    for graph, label, edges in zip(graphs, labels, edge_sets):
        main_correlations, _ = graph_creator.calculate_correlations(graph.graph["data"])
        habitat_tables = {
            kingdom: table[table.index.get_level_values("Habitat") == label]
            for kingdom, table in tables.items()
        }
        groups = habitat_tables[next(iter(kingdoms))].index.get_level_values("Group")
        for group in sorted(groups.unique()):
            group_tables = {
                kingdom: table[table.index.get_level_values("Group") == group]
                for kingdom, table in habitat_tables.items()
            }
            df = graph_creator.centered(
                network_table(group_tables, graph_creator.min_prevalence)
            )
            correlations, p_values = graph_creator.calculate_correlations(df)

            taxa = df.columns.intersection(main_correlations.columns)
            first, second = np.triu_indices(len(taxa), k=1)
            pairs = [frozenset(pair) for pair in zip(taxa[first], taxa[second])]
            same_sign = np.sign(correlations.loc[taxa, taxa].to_numpy()) == np.sign(
                main_correlations.loc[taxa, taxa].to_numpy()
            )
            significant = p_values.loc[taxa, taxa].to_numpy() < 0.05
            replicated = pd.Series(
                (same_sign & significant)[first, second], index=pairs
            )
            is_edge = replicated.index.isin(edges)
            is_shared = replicated.index.isin(shared)
            shared_by_group.setdefault(group, []).append(replicated[is_shared])

            rows.append(
                {
                    "habitat": HABITAT_LABELS[label],
                    "group": group,
                    "n": len(df),
                    "edges": len(edges),
                    "edges_tested": int(is_edge.sum()),
                    "edges_replicated": replicated[is_edge].mean(),
                    "shared": len(shared),
                    "shared_tested": int(is_shared.sum()),
                    "shared_replicated": replicated[is_shared].mean(),
                    "background_tested": int((~is_edge).sum()),
                    "background_replicated": replicated[~is_edge].mean(),
                }
            )
    for row in rows:
        both = pd.concat(shared_by_group[row["group"]], axis=1, join="inner")
        row["shared_tested_both"] = len(both)
        row["shared_replicated_both"] = int(both.all(axis=1).sum())
    return pd.DataFrame(rows)


def latex_replication(replication):
    """LaTeX table of `edge_replication`, one block per habitat."""
    table = pd.DataFrame(
        {
            "Habitat": replication["habitat"],
            "Group": replication["group"],
            "n": replication["n"],
            "Edges|tested": replication["edges_tested"],
            "Edges|repl.": 100 * replication["edges_replicated"],
            "Shared|tested": replication["shared_tested"],
            "Shared|repl.": 100 * replication["shared_replicated"],
            "Unlinked|repl.": 100 * replication["background_replicated"],
        }
    )
    return latex_table(
        [rows for _, rows in table.groupby("Habitat")],
        {
            "n": "{:d}",
            "Edges|tested": "{:d}",
            "Edges|repl.": "{:.0f}",
            "Shared|tested": "{:d}",
            "Shared|repl.": "{:.0f}",
            "Unlinked|repl.": "{:.0f}",
        },
    )


def main():
    print("-----------------")
    print("| CO-OCCURRENCE |")
    print("-----------------")

    plt.rcParams.update(FIGURE_STYLE)

    kingdoms = {kingdom: TAXONOMY for kingdom in KINGDOMS}
    graph_creator = CorrelationGraph()

    # One network per habitat
    graphs = []
    for habitat in HABITATS:
        graph = cooccurrence(
            kingdoms, graph_creator, years=YEARS, habitats=habitat, crops=CROPS
        )
        print(graph)
        graphs.append(graph)

    labels = HABITATS

    print("\nPer-graph metrics")
    print(compare_graph_metrics(graphs, labels).to_string())

    for graph, label in zip(graphs, labels):
        print(f"\nEdge-type summary for {label}")
        print(graph_edge_type_summary(graph))
        print(f"\nNode-type (kingdom) summary for {label}")
        print(graph_node_type_summary(graph))

    for metric in (
        "nodes_iou",
        "edges_iou",
    ):
        print(f"Pairwise {metric}")
        print(compare_graphs_pairwise(graphs, labels, metric))

    print("\nPairwise edges_iou for Fungi-Fungi edges")
    print(compare_graphs_pairwise(graphs, labels, "edges_iou", pair_type="Fungi-Fungi"))
    print("\nPairwise edges_iou for Bacteria-Bacteria edges")
    print(
        compare_graphs_pairwise(
            graphs, labels, "edges_iou", pair_type="Bacteria-Bacteria"
        )
    )
    print("\nPairwise edges_iou for Fungi-Bacteria edges")
    print(
        compare_graphs_pairwise(graphs, labels, "edges_iou", pair_type="Fungi-Bacteria")
    )

    print("\nPairwise nodes_iou for Fungi nodes")
    print(compare_graphs_pairwise(graphs, labels, "nodes_iou", pair_type="Fungi"))
    print("\nPairwise nodes_iou for Bacteria nodes")
    print(compare_graphs_pairwise(graphs, labels, "nodes_iou", pair_type="Bacteria"))

    # Plots network
    plot_diff_grid(graphs, labels)
    plot_common_only_detailed(graphs, labels)

    # Plots niche. Not in the paper. Uncomment these and their imports and pass
    # `annotate_niche=True` to `cooccurrence` to plot them again
    # plot_occurrence_vs_abundance_grid(graphs, labels)
    # plot_niche_grid(graphs, labels)
    # plot_niche_consistency(graphs, labels)
    # plot_niche_stability_and_degree_change(graphs, labels)
    # plot_degree_shift_scatter_labeled_split(graphs, labels)

    # Excel exports
    draws = shared_edge_draws(kingdoms, graph_creator)
    export_common_edges_to_excel("common_edges.xlsx", graphs, labels, draws)
    export_cooccurrence_results("cooccurrence.xlsx", graphs, labels)

    print("\nEdge replication in all other groups with both habitats")
    replication = edge_replication(graphs, labels, kingdoms, graph_creator)
    replication.to_csv("cooccurrence_validation.csv", index=False)
    write_latex_tables({"cooccurrence_validation": latex_replication(replication)})
    print(replication.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
