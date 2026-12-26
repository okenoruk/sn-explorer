"""Community detection (Leiden, Infomap, Louvain), evaluation metrics, and hyperparameter tuning."""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Optional

import igraph as ig
import networkx as nx
import pandas as pd


def networkx_to_igraph(G: nx.Graph) -> ig.Graph:
    """Convert a NetworkX graph to an igraph.Graph preserving node names and edge weights."""
    nodes_list = list(G.nodes())
    node_index = {node: i for i, node in enumerate(nodes_list)}

    g_ig = ig.Graph(directed=G.is_directed())
    g_ig.add_vertices(len(nodes_list))
    g_ig.vs["name"] = nodes_list

    edges_list = []
    weights = []
    for u, v, data in G.edges(data=True):
        edges_list.append((node_index[u], node_index[v]))
        weights.append(float(data.get("weight", 1.0)))

    g_ig.add_edges(edges_list)
    g_ig.es["weight"] = weights
    return g_ig


def evaluate_community(partition, graph: ig.Graph) -> tuple[float, float]:
    """Compute Coverage and Average Conductance for an igraph VertexClustering partition."""
    weights = graph.es["weight"] if "weight" in graph.es.attributes() else [1.0] * graph.ecount()
    crosses = partition.crossing()
    total_weight = sum(weights)

    internal_weight = sum(w for w, c in zip(weights, crosses) if not c)
    coverage = internal_weight / total_weight if total_weight > 0 else 0.0

    cut: dict[int, float] = defaultdict(float)
    vol: dict[int, float] = defaultdict(float)
    membership = partition.membership

    for edge, w, is_cross in zip(graph.es, weights, crosses):
        u, v = edge.source, edge.target
        c_u, c_v = membership[u], membership[v]
        vol[c_u] += w
        vol[c_v] += w
        if is_cross:
            cut[c_u] += w
            cut[c_v] += w

    conductances = [cut[c] / vol[c] if vol[c] > 0 else 0.0 for c in set(membership)]
    avg_conductance = sum(conductances) / len(conductances) if conductances else 0.0

    return round(coverage, 4), round(avg_conductance, 4)


def run_community_detection(
    G: nx.Graph,
    algorithms: list[str],
    leiden_obj: str = "modularity",
    leiden_resolution: float = 1.0,
    infomap_trials: int = 10,
    louvain_resolution: float = 1.0,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Run selected community detection algorithms and return comparison + size distributions."""
    if not algorithms:
        raise ValueError("Please select at least one community detection algorithm.")

    if progress_callback:
        progress_callback(0.08, "Converting NetworkX graph to igraph...")

    g_ig = networkx_to_igraph(G)
    g_ig_undirected = g_ig.as_undirected(combine_edges="sum") if g_ig.is_directed() else g_ig

    results: list[dict] = []
    distributions: dict[str, pd.DataFrame] = {}

    total_algos = len(algorithms)
    for idx, algo in enumerate(algorithms):
        base_pct = 0.15 + 0.8 * (idx / total_algos)
        if progress_callback:
            progress_callback(base_pct, f"Running {algo} community detection...")

        if algo == "Leiden":
            kwargs = {"objective_function": leiden_obj, "weights": "weight", "n_iterations": -1}
            if leiden_obj == "CPM" or leiden_resolution != 1.0:
                kwargs["resolution"] = leiden_resolution
            partition = g_ig.community_leiden(**kwargs)
            mod = g_ig.modularity(partition.membership, weights="weight")
            cov, cond = evaluate_community(partition, g_ig)
            param_str = f"obj={leiden_obj}, res={leiden_resolution}"
        elif algo == "Infomap":
            partition = g_ig.community_infomap(edge_weights="weight", trials=infomap_trials)
            mod = g_ig.modularity(partition.membership, weights="weight")
            cov, cond = evaluate_community(partition, g_ig)
            param_str = f"trials={infomap_trials}"
        elif algo == "Louvain":
            partition = g_ig_undirected.community_multilevel(weights="weight", resolution=louvain_resolution)
            mod = g_ig_undirected.modularity(partition.membership, weights="weight")
            cov, cond = evaluate_community(partition, g_ig_undirected)
            param_str = f"res={louvain_resolution}"
        else:
            continue

        num_comm = len(partition)
        results.append({
            "Algoritma": algo,
            "Parameter": param_str,
            "Jumlah Komunitas": num_comm,
            "Modularity Score": round(mod, 4),
            "Coverage": cov,
            "Average Conductance": cond,
        })

        sizes = pd.Series(partition.membership).value_counts().reset_index()
        sizes.columns = ["Community_ID", "Node_Count"]
        sizes["Community_ID"] = sizes["Community_ID"].apply(lambda x: f"Comm {x}")
        distributions[algo] = sizes.head(20)

    if progress_callback:
        progress_callback(1.0, "Community detection complete!")

    return pd.DataFrame(results), distributions


def run_hyperparameter_tuning(
    G: nx.Graph,
    leiden_objectives: list[str],
    leiden_resolutions: list[float],
    infomap_trials: list[int],
    louvain_resolutions: list[float],
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> pd.DataFrame:
    """Grid-search hyperparameters across Leiden, Infomap, and Louvain."""
    if progress_callback:
        progress_callback(0.05, "Preparing graph for hyperparameter tuning...")

    g_ig = networkx_to_igraph(G)
    g_ig_undirected = g_ig.as_undirected(combine_edges="sum") if g_ig.is_directed() else g_ig

    tasks = []
    for obj in leiden_objectives:
        for res in leiden_resolutions:
            tasks.append(("Leiden", obj, res))
    for t in infomap_trials:
        tasks.append(("Infomap", None, t))
    for res in louvain_resolutions:
        tasks.append(("Louvain", None, res))

    if not tasks:
        raise ValueError("No hyperparameter combinations selected.")

    tuning_results: list[dict] = []
    total = len(tasks)

    for idx, (algo, obj, val) in enumerate(tasks):
        if progress_callback:
            pct = 0.08 + 0.9 * (idx / total)
            label = f"{algo} ({obj}, res={val})" if obj else f"{algo} ({val})"
            progress_callback(pct, f"Tuning [{idx + 1}/{total}]: {label}...")

        try:
            if algo == "Leiden":
                partition = g_ig.community_leiden(
                    objective_function=obj,
                    weights="weight",
                    resolution=val,
                    n_iterations=-1,
                )
                mod = g_ig.modularity(partition.membership, weights="weight")
                cov, cond = evaluate_community(partition, g_ig)
                row_algo = f"Leiden ({obj})"
                row_param = f"res={val}"
            elif algo == "Infomap":
                partition = g_ig.community_infomap(edge_weights="weight", trials=int(val))
                mod = g_ig.modularity(partition.membership, weights="weight")
                cov, cond = evaluate_community(partition, g_ig)
                row_algo = "Infomap"
                row_param = f"trials={int(val)}"
            else:  # Louvain
                partition = g_ig_undirected.community_multilevel(weights="weight", resolution=val)
                mod = g_ig_undirected.modularity(partition.membership, weights="weight")
                cov, cond = evaluate_community(partition, g_ig_undirected)
                row_algo = "Louvain"
                row_param = f"res={val}"

            tuning_results.append({
                "Algoritma": row_algo,
                "Parameter": row_param,
                "Jumlah Komunitas": len(partition),
                "Modularity": round(mod, 4),
                "Coverage": cov,
                "Average Conductance": cond,
            })
        except Exception as exc:
            tuning_results.append({
                "Algoritma": f"{algo} ({obj})" if obj else algo,
                "Parameter": f"val={val} (error: {exc})",
                "Jumlah Komunitas": 0,
                "Modularity": 0.0,
                "Coverage": 0.0,
                "Average Conductance": 1.0,
            })

    df_tuning = pd.DataFrame(tuning_results)
    if not df_tuning.empty:
        df_tuning = df_tuning.sort_values(
            by=["Modularity", "Average Conductance"],
            ascending=[False, True],
        ).reset_index(drop=True)

    if progress_callback:
        progress_callback(1.0, "Hyperparameter tuning complete!")

    return df_tuning
