import numpy as np
import pandas as pd

from _preparation import (
    common_preparation,
    filter_prevalence,
    habitat_groups,
    mclr,
    rarefied_taxa_table,
    relative_abundances,
    resolve_filter,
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
    plot_occurrence_vs_abundance_grid,
)
from ncm import fit_ncm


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


def export_cooccurrence_results(path, graphs, labels):
    graph_metrics_df = pd.DataFrame(
        [graph_metrics(graph) for graph in graphs], index=labels
    )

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
    taxa, with the sign of their correlation in the main data.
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
    return pd.DataFrame(rows)


def latex_replication(replication):
    """LaTeX table of `edge_replication`, one block per habitat."""
    table = pd.DataFrame(
        {
            "Habitat": replication["habitat"],
            "Group": replication["group"],
            "n": replication["n"],
            "Edges tested": replication["edges_tested"],
            "Edges repl.": 100 * replication["edges_replicated"],
            "Shared tested": replication["shared_tested"],
            "Shared repl.": 100 * replication["shared_replicated"],
            "Unlinked repl.": 100 * replication["background_replicated"],
        }
    )
    edges = replication.groupby("habitat")["edges"].first()
    return latex_table(
        [table[table["Habitat"] == habitat] for habitat in edges.index],
        "cooccurrence_validation",
        "Replication of the network edges in all other groups with both "
        "habitats. An edge counts as replicated if its genera correlate with the "
        "same sign and $p < 0.05$ after the same preprocessing and centering. "
        "Tested: edges whose genera both passed the prevalence filter in the "
        "group, of "
        + ", ".join(f"{count} {habitat}" for habitat, count in edges.items())
        + f", and {replication['shared'].iloc[0]} shared edges; repl.: share of "
        "the tested edges that replicated~(\\%); unlinked: all other genus "
        "pairs, with the sign of their correlation in the main data. n: number "
        "of samples; FS: field soil; RH: rhizosphere; BMs: beneficial microbial "
        "consortium.",
        {
            "n": "{:d}",
            "Edges tested": "{:d}",
            "Edges repl.": "{:.0f}",
            "Shared tested": "{:d}",
            "Shared repl.": "{:.0f}",
            "Unlinked repl.": "{:.0f}",
        },
    )


def main():
    print("-----------------")
    print("| CO-OCCURRENCE |")
    print("-----------------")

    kingdoms = {kingdom: TAXONOMY for kingdom in KINGDOMS}
    graph_creator = CorrelationGraph()

    # One network per habitat, annotated with its own habitat's NCM
    # generalist/specialist classification.
    graphs = []
    for habitat in HABITATS:
        graph = cooccurrence(
            kingdoms,
            graph_creator,
            years=YEARS,
            habitats=habitat,
            crops=CROPS,
            annotate_niche=True,
        )
        print(graph)
        print(
            f"Expected chance edges: {graph.graph.get('chance_edges', float('nan')):.1f}"
        )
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

    for graph, label in zip(graphs, labels):
        print(f"\nNiche summary for {label}")
        print(niche_summary(graph).round(3).to_string())
    print("\nNiche status of the genera in both networks")
    print(niche_status_table(*graphs, labels)["status"].value_counts())

    # Plots network
    plot_diff_grid(graphs, labels)
    plot_common_only_detailed(graphs, labels)

    # Plots niche
    plot_occurrence_vs_abundance_grid(graphs, labels)
    # Not in the paper so far. Uncomment these and their imports to plot them again
    # plot_niche_grid(graphs, labels)
    # plot_niche_consistency(graphs, labels)
    # plot_niche_stability_and_degree_change(graphs, labels)
    # plot_degree_shift_scatter_labeled_split(graphs, labels)

    # Excel exports
    export_common_edges_to_excel("common_edges.xlsx", graphs, labels)
    export_cooccurrence_results("cooccurrence.xlsx", graphs, labels)

    print("\nEdge replication in all other groups with both habitats")
    replication = edge_replication(graphs, labels, kingdoms, graph_creator)
    replication.to_csv("cooccurrence_validation.csv", index=False)
    write_latex_tables({"cooccurrence_validation": latex_replication(replication)})
    print(replication.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
