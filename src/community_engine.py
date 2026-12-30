"""Community detection (Leiden, Infomap, Louvain, LPA, LDA), evaluation metrics, and hyperparameter tuning."""

from __future__ import annotations

from collections import defaultdict
import random
import time
from typing import Callable, Optional

import igraph as ig
import networkx as nx
import pandas as pd


DEFAULT_COMMUNITY_SEED = 42


def set_igraph_seed(seed: int = DEFAULT_COMMUNITY_SEED) -> None:
    """Seed igraph's RNG deterministically so tuning and rendering produce identical partitions."""
    ig.set_random_number_generator(random.Random(seed))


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


def _build_weighted_adjacency_csr(g_ig_undirected: ig.Graph):
    """Build a symmetric sparse CSR weighted adjacency matrix from an igraph graph."""
    from scipy.sparse import csr_matrix

    n = g_ig_undirected.vcount()
    if n == 0 or g_ig_undirected.ecount() == 0:
        return csr_matrix((n, n), dtype=float)

    weights = (
        g_ig_undirected.es["weight"]
        if "weight" in g_ig_undirected.es.attributes()
        else [1.0] * g_ig_undirected.ecount()
    )
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for e, w in zip(g_ig_undirected.es, weights):
        fw = max(float(w), 0.0)
        if fw == 0.0:
            continue
        u, v = e.source, e.target
        rows.append(u)
        cols.append(v)
        vals.append(fw)
        if u != v:
            rows.append(v)
            cols.append(u)
            vals.append(fw)

    return csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=float)


def run_lda_partition(
    g_ig_undirected: ig.Graph,
    n_components: int = 10,
    alpha: float = 0.1,
    beta: float = 0.1,
    max_iter: int = 15,
    random_state: int = 42,
):
    """Run Link-Based LDA community detection on a graph's weighted adjacency matrix.

    Each node is modeled as a document whose tokens are its weighted neighbors.
    Each node is assigned to its dominant latent topic (`argmax` of node-topic distribution).
    """
    from sklearn.decomposition import LatentDirichletAllocation

    n_nodes = g_ig_undirected.vcount()
    if n_nodes < 2:
        return ig.VertexClustering(g_ig_undirected, membership=[0] * n_nodes)

    k = max(2, min(int(n_components), n_nodes))
    adj = _build_weighted_adjacency_csr(g_ig_undirected)

    lda = LatentDirichletAllocation(
        n_components=k,
        doc_topic_prior=float(alpha),
        topic_word_prior=float(beta),
        max_iter=int(max_iter),
        learning_method="batch",
        random_state=random_state,
    )
    doc_topic = lda.fit_transform(adj)
    raw_membership = doc_topic.argmax(axis=1).tolist()

    # Re-index community IDs consecutively (0..m-1) for clean VertexClustering indexing
    id_map: dict[int, int] = {}
    membership: list[int] = []
    for cid in raw_membership:
        if cid not in id_map:
            id_map[cid] = len(id_map)
        membership.append(id_map[cid])

    return ig.VertexClustering(g_ig_undirected, membership=membership)


def run_lpa_partition(
    g_ig_undirected: ig.Graph,
    use_weights: bool = True,
    trials: int = 1,
    seed: int = DEFAULT_COMMUNITY_SEED,
):
    """Run Label Propagation Algorithm (LPA) on an undirected igraph graph.

    Runs `trials` independent seeded iterations and returns the partition with
    the highest modularity.
    """
    n_nodes = g_ig_undirected.vcount()
    if n_nodes < 2:
        return ig.VertexClustering(g_ig_undirected, membership=[0] * n_nodes)

    weight_attr = "weight" if (use_weights and "weight" in g_ig_undirected.es.attributes()) else None
    n_trials = max(1, int(trials))

    best_part = None
    best_mod = float("-inf")
    for t_idx in range(n_trials):
        set_igraph_seed(seed + t_idx)
        part = g_ig_undirected.community_label_propagation(weights=weight_attr)
        mod = g_ig_undirected.modularity(part.membership, weights=weight_attr)
        if mod > best_mod or best_part is None:
            best_mod = mod
            best_part = part

    return best_part


def run_community_detection(
    G: nx.Graph,
    algorithms: list[str],
    leiden_obj: str = "modularity",
    leiden_resolution: float = 1.0,
    infomap_trials: int = 10,
    louvain_resolution: float = 1.0,
    lpa_weighted: bool = True,
    lpa_trials: int = 5,
    lda_n_components: int = 10,
    lda_alpha: float = 0.1,
    lda_beta: float = 0.1,
    lda_max_iter: int = 15,
    seed: int = DEFAULT_COMMUNITY_SEED,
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

        set_igraph_seed(seed)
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
        elif algo == "LPA":
            partition = run_lpa_partition(
                g_ig_undirected,
                use_weights=lpa_weighted,
                trials=lpa_trials,
                seed=seed,
            )
            mod = g_ig_undirected.modularity(
                partition.membership,
                weights="weight" if lpa_weighted else None,
            )
            cov, cond = evaluate_community(partition, g_ig_undirected)
            mode_str = "weighted" if lpa_weighted else "unweighted"
            param_str = f"mode={mode_str}, trials={int(lpa_trials)}"
        elif algo == "LDA":
            partition = run_lda_partition(
                g_ig_undirected,
                n_components=lda_n_components,
                alpha=lda_alpha,
                beta=lda_beta,
                max_iter=lda_max_iter,
                random_state=seed,
            )
            mod = g_ig_undirected.modularity(partition.membership, weights="weight")
            cov, cond = evaluate_community(partition, g_ig_undirected)
            param_str = f"k={lda_n_components}, a={lda_alpha}, b={lda_beta}"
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


def parse_number_list(raw: str, cast=float) -> list:
    """Parse a comma-separated string of numbers (e.g., '0.25, 0.75, 1.2')."""
    values = []
    for part in raw.split(","):
        cleaned = part.strip()
        if not cleaned:
            continue
        values.append(cast(cleaned))
    return values


def run_hyperparameter_tuning(
    G: nx.Graph,
    leiden_objectives: list[str],
    leiden_resolutions: list[float],
    infomap_trials: list[int],
    louvain_resolutions: list[float],
    k_core_values: Optional[list[int]] = None,
    lpa_trials: Optional[list[int]] = None,
    lpa_weighted: bool = True,
    lda_k_values: Optional[list[int]] = None,
    lda_alphas: Optional[list[float]] = None,
    lda_betas: Optional[list[float]] = None,
    lda_max_iter: int = 15,
    seed: int = DEFAULT_COMMUNITY_SEED,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> pd.DataFrame:
    """Grid-search hyperparameters (including K-Core filters) across Leiden, Infomap, Louvain, LPA, and LDA.

    Args:
        k_core_values: List of k-core thresholds to evaluate. Use `0` for the full graph
            (no k-core filtering). Defaults to `[0]` when omitted.
        lpa_trials: List of trial counts for Label Propagation Algorithm (picks best modularity).
        lpa_weighted: Whether LPA uses edge weights.
        lda_k_values: List of topic/community counts `n_components` for Link-Based LDA.
        lda_alphas: List of `doc_topic_prior` values (smaller values yield sharper assignments).
        lda_betas: List of `topic_word_prior` values (smaller values sharpen neighbor profiles).
        lda_max_iter: Maximum EM iterations for LDA variational inference.
        seed: Deterministic RNG seed shared with `render_sna_graph` for consistent counts.
    """
    if progress_callback:
        progress_callback(0.05, "Preparing graph(s) for hyperparameter tuning...")

    k_values = k_core_values if k_core_values else [0]
    # Deduplicate while preserving order
    k_values = list(dict.fromkeys(int(k) for k in k_values if int(k) >= 0))
    if not k_values:
        k_values = [0]

    algo_tasks = []
    for obj in leiden_objectives:
        for res in leiden_resolutions:
            algo_tasks.append(("Leiden", obj, float(res)))
    for t in infomap_trials:
        algo_tasks.append(("Infomap", None, int(t)))
    for res in louvain_resolutions:
        algo_tasks.append(("Louvain", None, float(res)))
    if lpa_trials:
        for lt in lpa_trials:
            algo_tasks.append(("LPA", None, (bool(lpa_weighted), int(lt))))
    if lda_k_values:
        alphas = lda_alphas if lda_alphas else [0.1]
        betas = lda_betas if lda_betas else [0.1]
        for lk in lda_k_values:
            for la in alphas:
                for lb in betas:
                    algo_tasks.append(("LDA", None, (int(lk), float(la), float(lb))))

    if not algo_tasks:
        raise ValueError("No hyperparameter combinations selected.")

    # Pre-build filtered graphs for each k-core threshold
    kcore_graphs: list[tuple[int, nx.Graph, Optional[ig.Graph], Optional[ig.Graph]]] = []
    for k in k_values:
        if k == 0:
            G_sub = G
        else:
            G_no_loops = G.copy()
            G_no_loops.remove_edges_from(nx.selfloop_edges(G_no_loops))
            G_sub = nx.k_core(G_no_loops, k=k)
        if G_sub.number_of_nodes() == 0 or G_sub.number_of_edges() == 0:
            kcore_graphs.append((k, G_sub, None, None))
        else:
            g_ig = networkx_to_igraph(G_sub)
            g_ig_undirected = g_ig.as_undirected(combine_edges="sum") if g_ig.is_directed() else g_ig
            kcore_graphs.append((k, G_sub, g_ig, g_ig_undirected))

    tuning_results: list[dict] = []
    total = len(kcore_graphs) * len(algo_tasks)
    step_idx = 0

    for k, G_sub, g_ig, g_ig_undirected in kcore_graphs:
        k_label = "Full (k=0)" if k == 0 else f"k={k}"
        n_nodes = G_sub.number_of_nodes()
        n_edges = G_sub.number_of_edges()

        if g_ig is None:
            for algo, obj, val in algo_tasks:
                step_idx += 1
                if algo == "LDA":
                    lk, la, lb = val
                    p_str = f"k={lk}, a={la}, b={lb}"
                elif algo == "LPA":
                    w_flag, lt = val
                    mode_str = "weighted" if w_flag else "unweighted"
                    p_str = f"mode={mode_str}, trials={int(lt)}"
                elif algo == "Infomap":
                    p_str = f"trials={int(val)}"
                else:
                    p_str = f"res={val}"
                tuning_results.append({
                    "K-Core": k_label,
                    "Nodes": 0,
                    "Edges": 0,
                    "Algoritma": f"{algo} ({obj})" if obj else algo,
                    "Parameter": p_str,
                    "Jumlah Komunitas": 0,
                    "Modularity": 0.0,
                    "Coverage": 0.0,
                    "Average Conductance": 1.0,
                    "Runtime (s)": 0.0,
                })
            continue

        for algo, obj, val in algo_tasks:
            step_idx += 1
            if progress_callback:
                pct = 0.08 + 0.9 * (step_idx / max(1, total))
                if algo == "LDA":
                    lk, la, lb = val
                    label = f"{k_label} | LDA (k={lk}, a={la}, b={lb})"
                elif algo == "LPA":
                    w_flag, lt = val
                    mode_str = "weighted" if w_flag else "unweighted"
                    label = f"{k_label} | LPA ({mode_str}, trials={int(lt)})"
                elif obj:
                    label = f"{k_label} | {algo} ({obj}, res={val})"
                else:
                    label = f"{k_label} | {algo} ({val})"
                progress_callback(pct, f"Tuning [{step_idx}/{total}]: {label}...")

            t_start = time.perf_counter()
            try:
                set_igraph_seed(seed)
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
                elif algo == "LPA":
                    w_flag, lt = val
                    partition = run_lpa_partition(
                        g_ig_undirected,
                        use_weights=w_flag,
                        trials=lt,
                        seed=seed,
                    )
                    mod = g_ig_undirected.modularity(
                        partition.membership,
                        weights="weight" if w_flag else None,
                    )
                    cov, cond = evaluate_community(partition, g_ig_undirected)
                    row_algo = "LPA"
                    mode_str = "weighted" if w_flag else "unweighted"
                    row_param = f"mode={mode_str}, trials={int(lt)}"
                elif algo == "LDA":
                    lk, la, lb = val
                    partition = run_lda_partition(
                        g_ig_undirected,
                        n_components=lk,
                        alpha=la,
                        beta=lb,
                        max_iter=lda_max_iter,
                        random_state=seed,
                    )
                    mod = g_ig_undirected.modularity(partition.membership, weights="weight")
                    cov, cond = evaluate_community(partition, g_ig_undirected)
                    row_algo = "LDA"
                    row_param = f"k={lk}, a={la}, b={lb}"
                else:  # Louvain
                    partition = g_ig_undirected.community_multilevel(weights="weight", resolution=val)
                    mod = g_ig_undirected.modularity(partition.membership, weights="weight")
                    cov, cond = evaluate_community(partition, g_ig_undirected)
                    row_algo = "Louvain"
                    row_param = f"res={val}"

                elapsed_s = round(time.perf_counter() - t_start, 4)

                tuning_results.append({
                    "K-Core": k_label,
                    "Nodes": n_nodes,
                    "Edges": n_edges,
                    "Algoritma": row_algo,
                    "Parameter": row_param,
                    "Jumlah Komunitas": len(partition),
                    "Modularity": round(mod, 4),
                    "Coverage": cov,
                    "Average Conductance": cond,
                    "Runtime (s)": elapsed_s,
                })
            except Exception as exc:
                elapsed_s = round(time.perf_counter() - t_start, 4)
                tuning_results.append({
                    "K-Core": k_label,
                    "Nodes": n_nodes,
                    "Edges": n_edges,
                    "Algoritma": f"{algo} ({obj})" if obj else algo,
                    "Parameter": f"val={val} (error: {exc})",
                    "Jumlah Komunitas": 0,
                    "Modularity": 0.0,
                    "Coverage": 0.0,
                    "Average Conductance": 1.0,
                    "Runtime (s)": elapsed_s,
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
