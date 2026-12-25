import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from adjustText import adjust_text
from matplotlib.lines import Line2D

from _settings import (
    FIGURE_WIDTH,
    HABITAT_LABELS,
    HABITAT_NAMES,
    KINGDOM_COLORS,
    KINGDOM_MARKERS,
    SEED,
)
from _utils import (
    _parse_node_kingdom,
    calc_iou,
    edge_kingdom_type,
    genus_name,
    panel_labels,
)

# Edges between genera of one kingdom take its color, fungal-bacterial edges
# dark grey
EDGE_COLORS = {
    "Fungi-Fungi": KINGDOM_COLORS["Fungi"],
    "Bacteria-Bacteria": KINGDOM_COLORS["Bacteria"],
    "Fungi-Bacteria": "0.3",
}


### (1) ###
def graph_metrics(G: nx.Graph) -> dict:
    """
    Summary statistics for a single graph.

    Diameter / average shortest path length are reported on the largest
    connected component (they are undefined for disconnected graphs).
    """
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    if n_nodes == 0:
        return {
            "nodes": 0,
            "edges": 0,
            "density": 0.0,
            "avg_degree": 0.0,
            "components": 0,
            "largest_cc": 0,
            "diameter": float("nan"),
            "avg_shortest_path": float("nan"),
            "avg_clustering": 0.0,
            "modularity": -1.0,
            **_chance_edges(G),
        }

    degrees = [d for _, d in G.degree()]
    components = list(nx.connected_components(G))
    largest_cc = max(components, key=len)
    H = G.subgraph(largest_cc)
    return {
        "nodes": n_nodes,
        "edges": n_edges,
        "density": nx.density(G),
        "avg_degree": float(np.mean(degrees)),
        "components": len(components),
        "largest_cc": len(largest_cc),
        "diameter": nx.diameter(H),
        "avg_shortest_path": nx.average_shortest_path_length(H),
        "avg_clustering": nx.average_clustering(G),
        # Edge weights are signed correlations, which modularity cannot handle,
        # so communities (Louvain, fixed seed) and modularity use the unweighted graph.
        "modularity": nx.community.modularity(
            G, nx.community.louvain_communities(G, weight=None, seed=SEED), weight=None
        ),
        **_chance_edges(G),
    }


def _chance_edges(G: nx.Graph) -> dict:
    # Edges without any association (see `CorrelationGraph.chance_edges`): mean
    # and central 95 % of the shuffles. NaN for other graph types.
    counts = G.graph.get("chance_edges", [np.nan])
    low, high = np.percentile(counts, [2.5, 97.5])
    return {
        "chance_edges": np.mean(counts),
        "chance_edges_low": low,
        "chance_edges_high": high,
    }


def compare_graph_metrics(graphs: list[nx.Graph], labels: list[str]) -> pd.DataFrame:
    """One row per graph with `graph_metrics` columns."""
    return pd.DataFrame([graph_metrics(g) for g in graphs], index=labels)


### (1) ###


### (2) ###
def _node_color(G: nx.Graph, node):
    return KINGDOM_COLORS.get(_parse_node_kingdom(G, node), "0.5")


def _edge_color(edge_type: str):
    return EDGE_COLORS.get(edge_type, "0.5")


### (2) ###


### (3) ###
def _filter_graph_by_node_kingdom(G: nx.Graph, kingdom: str | None) -> nx.Graph:
    if kingdom is None:
        return G
    return graph_subgraph_by_node_kingdom(G, kingdom)


def _filter_graph_by_edge_type(G: nx.Graph, edge_type: str | None) -> nx.Graph:
    if edge_type is None:
        return G
    return graph_subgraph_by_edge_kingdom(G, edge_type)


def _iou_nodes(g1, g2, pair_type: str | None = None):
    if pair_type is None:
        return calc_iou(list(g1.nodes), list(g2.nodes))
    g1 = _filter_graph_by_node_kingdom(g1, pair_type)
    g2 = _filter_graph_by_node_kingdom(g2, pair_type)
    return calc_iou(list(g1.nodes), list(g2.nodes))


def _iou_edges(g1, g2, pair_type: str | None = None):
    """Shared edges (see `shared_edges`) divided by all edges of both graphs."""
    g1 = _filter_graph_by_edge_type(g1, pair_type)
    g2 = _filter_graph_by_edge_type(g2, pair_type)
    union = _canonical_edges(g1) | _canonical_edges(g2)
    return len(shared_edges(g1, g2)) / len(union) if union else float("nan")


_METRICS = {
    "nodes_iou": _iou_nodes,
    "edges_iou": _iou_edges,
}
### (3) ###


### (4) ###
def _sorted_edge_subgraph(G: nx.Graph, edges) -> nx.Graph:
    """
    Copy of the edge subgraph of `G` with its nodes in sorted order. The node
    order of `G.edge_subgraph` can follow a Python set, which changes between
    runs, and seeded layouts such as `nx.spring_layout` depend on it.
    """
    subgraph = G.edge_subgraph(edges)
    H = nx.Graph()
    H.graph.update(subgraph.graph)
    H.add_nodes_from(sorted(subgraph.nodes(data=True)))
    H.add_edges_from(
        sorted(subgraph.edges(data=True), key=lambda edge: sorted(edge[:2]))
    )
    return H


def _canonical_edges(G: nx.Graph):
    """Return edges as a set of sorted tuples (so (a,b) == (b,a))."""
    return {tuple(sorted(e)) for e in G.edges}


def shared_edges(G1: nx.Graph, G2: nx.Graph):
    """
    Edges present in both graphs with the same sign of association, as sorted
    (u, v) tuples. The graphs are undirected, so (a, b) and (b, a) are the same
    edge; an edge that is positive in one graph and negative in the other is
    not shared.
    """
    common = _canonical_edges(G1) & _canonical_edges(G2)
    return sorted(
        (u, v)
        for u, v in common
        if G1.edges[u, v].get("positive_association")
        == G2.edges[u, v].get("positive_association")
    )


### (4) ###


### (5) ###
def compare_graphs_pairwise(
    graphs: list[nx.Graph],
    labels: list[str],
    metric: str,
    pair_type: str | None = None,
    **metric_kwargs,
):
    """
    Pairwise matrix of `metric` across `graphs`.

    Supported metrics: `nodes_iou`, `edges_iou`

    For `edges_iou`, `pair_type` can be used to restrict the comparison to
    a specific edge type:

      - `pair_type='Fungi-Fungi'`
      - `pair_type='Bacteria-Bacteria'`
      - `pair_type='Fungi-Bacteria'`

    For `nodes_iou`, `pair_type` can be used to restrict the comparison to a
    specific kingdom's node set:

      - `pair_type='Fungi'`
      - `pair_type='Bacteria'`

    The matrix itself does not label the selected pair type; it only computes
    the requested metric on the filtered node or edge set.
    """
    if metric not in _METRICS:
        raise ValueError(f"Unknown metric: {metric} (available: {sorted(_METRICS)})")
    fn = _METRICS[metric]
    matrix = pd.DataFrame(index=labels, columns=labels, dtype=float)
    for i, gi in enumerate(graphs):
        for j, gj in enumerate(graphs):
            if metric in {"edges_iou", "nodes_iou"}:
                matrix.iloc[i, j] = fn(gi, gj, pair_type=pair_type, **metric_kwargs)
            else:
                if pair_type is not None:
                    raise ValueError(
                        "pair_type is only supported for metrics 'edges_iou' and 'nodes_iou'"
                    )
                matrix.iloc[i, j] = fn(gi, gj, **metric_kwargs)
    return matrix


### (5) ###


### (6) ###
def graph_subgraph_by_node_kingdom(G: nx.Graph, kingdom: str):
    nodes = [n for n in G.nodes if _parse_node_kingdom(G, n) == kingdom]
    return G.subgraph(nodes).copy()


def graph_subgraph_by_edge_kingdom(G: nx.Graph, edge_type: str):
    H = nx.Graph()
    for u, v, data in G.edges(data=True):
        if edge_kingdom_type(G, u, v) == edge_type:
            H.add_edge(u, v, **data)
    nx.set_node_attributes(H, {n: G.nodes[n] for n in H.nodes})
    return H


def graph_node_type_summary(G: nx.Graph) -> pd.DataFrame:
    """Summarize each kingdom's induced subgraph by node type."""
    kingdoms = sorted(
        {
            _parse_node_kingdom(G, n)
            for n in G.nodes
            if _parse_node_kingdom(G, n) is not None
        }
    )
    summary = []
    for kingdom in kingdoms:
        sub = graph_subgraph_by_node_kingdom(G, kingdom)
        degrees = [d for _, d in sub.degree()]
        summary.append(
            {
                "kingdom": kingdom,
                "nodes": sub.number_of_nodes(),
                "edges": sub.number_of_edges(),
                "density": nx.density(sub),
                "avg_degree": float(np.mean(degrees)) if degrees else 0.0,
                "components": nx.number_connected_components(sub),
            }
        )
    return pd.DataFrame(summary).set_index("kingdom")


def graph_edge_type_summary(G: nx.Graph, include_nodes: bool = False):
    """Summarize edge-type-specific subgraphs.

    The edge sets for different types are disjoint, but nodes may appear in
    more than one edge-type subgraph. By default, the table reports only
    edge-focused metrics so it is not misleading.
    """
    counts: dict[str, int] = {}
    for u, v in G.edges():
        et = edge_kingdom_type(G, u, v)
        counts[et] = counts.get(et, 0) + 1
    summary = []
    for edge_type, count in sorted(counts.items()):
        sub = graph_subgraph_by_edge_kingdom(G, edge_type)
        row = {
            "edge_type": edge_type,
            "edges": count,
            "density": nx.density(sub),
            "avg_degree": float(np.mean([d for _, d in sub.degree()]))
            if sub.number_of_nodes() > 0
            else 0.0,
        }
        if include_nodes:
            row["active_nodes"] = sub.number_of_nodes()
        summary.append(row)
    return pd.DataFrame(summary).set_index("edge_type")


### (6) ###


### (7) ###
def _layout(G: nx.Graph, scaling_ratio=2):
    """
    Seeded ForceAtlas2 layout. Strong gravity keeps small components close, and
    a larger `scaling_ratio` spreads the nodes, e.g., to leave room for labels.
    """
    return nx.forceatlas2_layout(
        G,
        seed=SEED,
        max_iter=500,
        strong_gravity=True,
        gravity=0.5,
        scaling_ratio=scaling_ratio,
    )


def _draw_network(ax, G: nx.Graph, pos, node_size, edge_width):
    """Edges by kingdom pair (color) and nodes by kingdom (color, shape), no axes."""
    for edge_type, color in EDGE_COLORS.items():
        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=[e for e in G.edges if edge_kingdom_type(G, *e) == edge_type],
            edge_color=color,
            width=edge_width,
            alpha=0.5,
            ax=ax,
        )
    for kingdom, marker in KINGDOM_MARKERS.items():
        nx.draw_networkx_nodes(
            G,
            pos,
            nodelist=[n for n in G.nodes if _parse_node_kingdom(G, n) == kingdom],
            node_color=KINGDOM_COLORS[kingdom],
            node_shape=marker,
            node_size=node_size,
            edgecolors="white",
            linewidths=0.3,
            ax=ax,
        )
    ax.set_aspect("equal")
    ax.set_anchor("N")
    ax.set_axis_off()


def _network_legend(fig):
    def handle(**kwargs):
        return Line2D([], [], **kwargs)

    fig.legend(
        handles=[
            handle(
                marker=KINGDOM_MARKERS[kingdom],
                markersize=4,
                linestyle="none",
                color=color,
                label=kingdom,
            )
            for kingdom, color in KINGDOM_COLORS.items()
        ]
        + [
            handle(color=color, label=edge_type.replace("-", "--"))
            for edge_type, color in EDGE_COLORS.items()
        ],
        loc="outside lower center",
        ncols=len(KINGDOM_COLORS) + len(EDGE_COLORS),
    )


def plot_diff_grid(
    graphs: list[nx.Graph],
    labels: list[str],
    path: str = "cooccurrence_networks.pdf",
    node_size: float = 6,
    edge_width: float = 0.4,
):
    """
    Network of each habitat (rows): all edges, the edges only in this habitat,
    and the edges of both (see `shared_edges`), with the node positions of the
    full network in all three panels.
    """
    if len(graphs) != 2:
        raise ValueError("Exactly 2 graphs are required.")

    shared = set(shared_edges(graphs[0], graphs[1]))
    fig, axes = plt.subplots(2, 3, figsize=(FIGURE_WIDTH, 0.74 * FIGURE_WIDTH))
    names = []
    for row_axes, G, label in zip(axes, graphs, labels):
        edges = _canonical_edges(G)
        pos = _layout(_sorted_edge_subgraph(G, edges))
        xy = np.array(list(pos.values()))
        margin = 0.04 * np.ptp(xy, axis=0)
        panels = {"all": edges, "unique": edges - shared, "shared": shared}
        for ax, (name, subset) in zip(row_axes, panels.items()):
            H = _sorted_edge_subgraph(G, subset)
            _draw_network(ax, H, pos, node_size, edge_width)
            ax.set_xlim(xy[:, 0].min() - margin[0], xy[:, 0].max() + margin[0])
            ax.set_ylim(xy[:, 1].min() - margin[1], xy[:, 1].max() + margin[1])
            names.append(f"{HABITAT_NAMES[label]}, {name} edges")
    panel_labels(axes, names)
    _network_legend(fig)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_common_only_detailed(
    graphs: list[nx.Graph],
    labels: list[str],
    path: str = "cooccurrence_shared_edges.pdf",
    node_size: float = 30,
    edge_width: float = 0.8,
):
    """Edges of both networks (see `shared_edges`) by kingdom pair, with genus names."""
    if len(graphs) != 2:
        raise ValueError("Exactly 2 graphs required.")

    common_edges = shared_edges(graphs[0], graphs[1])
    if not common_edges:
        print("No common edges found.")
        return

    G_common = _sorted_edge_subgraph(graphs[0], common_edges)
    # One panel per kingdom pair with shared edges, as wide as its network
    panels = {
        edge_type: _sorted_edge_subgraph(
            G_common,
            [e for e in G_common.edges if edge_kingdom_type(G_common, *e) == edge_type],
        )
        for edge_type in EDGE_COLORS
    }
    panels = {edge_type: H for edge_type, H in panels.items() if H.number_of_edges()}
    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(FIGURE_WIDTH, 0.65 * FIGURE_WIDTH),
        width_ratios=[np.sqrt(H.number_of_nodes()) for H in panels.values()],
        squeeze=False,
    )
    for ax, (edge_type, H) in zip(axes[0], panels.items()):
        pos = _layout(H, scaling_ratio=10)
        _draw_network(ax, H, pos, node_size, edge_width)
        texts = [
            ax.text(
                *pos[node],
                genus_name(node.split(":")[-1]),
                bbox={"facecolor": "white", "alpha": 0.8, "linewidth": 0, "pad": 0.5},
            )
            for node in H.nodes
        ]
        # A fixed number of iterations instead of the default time limit, as the
        # label positions would otherwise change between runs
        adjust_text(
            texts,
            *zip(*pos.values()),
            ax=ax,
            expand=(1.3, 2.5),
            force_text=(0.3, 0.5),
            iter_lim=500,
            time_lim=None,
            arrowprops={"arrowstyle": "-", "color": "0.5", "lw": 0.4},
        )
    panel_labels(axes, [edge_type.replace("-", "--") for edge_type in panels])
    fig.savefig(path)
    plt.close(fig)
    return path


### (7) ###


### (8) ###
def export_common_edges_to_excel(
    path: str,
    graphs: list[nx.Graph],
    labels: list[str],
    draws: dict,
):
    """
    Table of the `shared_edges` with their correlation in both graphs and the
    number of rarefactions in which they are shared (`draws`: {(u, v): number}).
    """
    if len(graphs) != 2:
        raise ValueError("Exactly 2 graphs required.")

    common_edges = shared_edges(graphs[0], graphs[1])

    if not common_edges:
        print("No common edges found to export.")
        return

    data = []
    G_ref = graphs[0]

    for u, v in common_edges:
        e_type = edge_kingdom_type(G_ref, u, v)

        name_u = u.split(":")[-1]
        name_v = v.split(":")[-1]

        data.append(
            {
                "Edge_Type": e_type,
                "Taxon_1": name_u,
                "Taxon_2": name_v,
                **{
                    f"Correlation_{HABITAT_LABELS[label]}": graph[u][v]["weight"]
                    for graph, label in zip(graphs, labels)
                },
                "Draws": draws.get((u, v), 0),
            }
        )

    df = pd.DataFrame(data)
    df = df.sort_values(by=["Edge_Type", "Draws"], ascending=[True, False])

    df.to_excel(path, index=False)
    print(f"Common edges exported to {path} ({len(df)} edges).")
    return path


### (8) ###
