"""Social Network Analysis graph construction, overview metrics, and centrality calculations."""

from __future__ import annotations

from collections import defaultdict
import io
from operator import itemgetter
from typing import Callable, Optional

from community import community_louvain
import networkx as nx
import pandas as pd


def build_retweet_graph(
    df: pd.DataFrame,
    source_col: str = "screen_name",
    target_col: str = "username",
    source_followers_col: Optional[str] = "followers_count",
    target_followers_col: Optional[str] = "followers",
    directed: bool = True,
    min_weight: int = 1,
    remove_self_loops: bool = False,
) -> tuple[nx.Graph, pd.DataFrame]:
    """Build a NetworkX interaction graph (retweeter -> original author) with follower attributes."""
    if source_col not in df.columns or target_col not in df.columns:
        raise KeyError(f"Required columns '{source_col}' and '{target_col}' not found in dataset.")

    cols = [source_col, target_col]
    work = df.copy()
    work[cols] = work[cols].astype(str).apply(lambda x: x.str.strip().str.lower())

    work = work[
        work[source_col].notna()
        & work[target_col].notna()
        & (work[source_col] != "")
        & (work[target_col] != "")
        & (work[source_col] != "nan")
        & (work[target_col] != "nan")
    ]

    if remove_self_loops:
        work = work[work[source_col] != work[target_col]]

    edges = (
        work.groupby([source_col, target_col])
        .size()
        .reset_index(name="weight")
        .rename(columns={source_col: "source", target_col: "target"})
    )

    if min_weight > 1:
        edges = edges[edges["weight"] >= min_weight].reset_index(drop=True)

    if edges.empty:
        raise ValueError("No edges remain after filtering. Try lowering Minimum Edge Weight.")

    graph_cls = nx.DiGraph if directed else nx.Graph
    G = nx.from_pandas_edgelist(
        edges,
        source="source",
        target="target",
        edge_attr="weight",
        create_using=graph_cls(),
    )

    # Attach followers_count attribute to nodes
    follower_frames = []
    if target_followers_col and target_followers_col in work.columns:
        follower_frames.append(
            work[[target_col, target_followers_col]].rename(
                columns={target_col: "account", target_followers_col: "followers_count"}
            )
        )
    if source_followers_col and source_followers_col in work.columns:
        follower_frames.append(
            work[[source_col, source_followers_col]].rename(
                columns={source_col: "account", source_followers_col: "followers_count"}
            )
        )

    if follower_frames:
        followers = pd.concat(follower_frames, ignore_index=True)
        followers["followers_count"] = pd.to_numeric(followers["followers_count"], errors="coerce").fillna(0)
        followers_dict = followers.groupby("account")["followers_count"].max().astype(int).to_dict()
        nx.set_node_attributes(G, followers_dict, "followers_count")
    else:
        nx.set_node_attributes(G, 0, "followers_count")

    edges_sorted = edges.sort_values(by="weight", ascending=False).reset_index(drop=True)
    return G, edges_sorted


def iter_network_overview_steps(
    G: nx.Graph,
    betweenness_k: int = 500,
    eigenvector_max_iter: int = 5000,
    compute_closeness: bool = False,
    top_n: int = 10,
    existing_summary: Optional[dict] = None,
    existing_actors: Optional[pd.DataFrame] = None,
    existing_outdegree: Optional[pd.DataFrame] = None,
    existing_eigenvector: Optional[pd.DataFrame] = None,
    existing_closeness: Optional[pd.DataFrame] = None,
):
    """Yield Network Overview metrics incrementally so results display and save step by step.

    Already-computed sections supplied via `existing_*` arguments are preserved and skipped,
    allowing interrupted runs to resume without restarting from scratch.

    Yields:
        Tuple of `(step_name, progress_0_to_1, status_message, state_dict)`.
    """
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    if n_nodes == 0:
        raise ValueError("Graph has 0 nodes.")

    summary_data: dict[str, str] = dict(existing_summary) if existing_summary else {}
    top_actors = existing_actors.copy() if (existing_actors is not None and not existing_actors.empty) else None
    df_out = existing_outdegree.copy() if (existing_outdegree is not None and not existing_outdegree.empty) else None
    df_eig = existing_eigenvector.copy() if (existing_eigenvector is not None and not existing_eigenvector.empty) else None
    df_closeness = existing_closeness.copy() if (existing_closeness is not None and not existing_closeness.empty) else None

    G_undirected = G.to_undirected() if G.is_directed() else G

    def _snapshot() -> dict:
        return {
            "summary": dict(summary_data),
            "top_actors": top_actors,
            "top_outdegree": df_out,
            "top_eigenvector": df_eig,
            "top_closeness": df_closeness,
        }

    # Step 1: Basic graph info
    basic_keys = {"Jumlah Node", "Jumlah Edge", "Average Degree", "Network Density", "Readable Density"}
    if not basic_keys.issubset(summary_data.keys()):
        avg_degree = sum(dict(G.degree()).values()) / n_nodes
        density = nx.density(G)
        summary_data.update({
            "Jumlah Node": f"{n_nodes:,}",
            "Jumlah Edge": f"{n_edges:,}",
            "Average Degree": f"{avg_degree:.2f}",
            "Network Density": f"{density:.6f}",
            "Readable Density": f"{density * 100:.4f}%",
        })
        yield ("basic", 0.12, "Computed basic graph statistics.", _snapshot())
    else:
        density = float(summary_data["Network Density"])
        yield ("basic", 0.12, "Loaded cached basic graph statistics.", _snapshot())

    # Step 2: Clustering coefficient
    if "Average Clustering Coef" not in summary_data:
        clustering = nx.average_clustering(G_undirected)
        summary_data["Average Clustering Coef"] = f"{clustering:.4f}"
        yield ("clustering", 0.24, "Computed average clustering coefficient.", _snapshot())
    else:
        clustering = float(summary_data["Average Clustering Coef"])
        yield ("clustering", 0.24, "Loaded cached clustering coefficient.", _snapshot())

    # Step 3: Connected components & cohesion
    comp_keys = {
        "Connected Components",
        "Largest Connected Comp",
        "LCC Proportion",
        "Average Path Length",
        "Cohesion Index",
    }
    if not comp_keys.issubset(summary_data.keys()):
        components = nx.number_connected_components(G_undirected)
        largest_cc = max(nx.connected_components(G_undirected), key=len)
        lcc_size = len(largest_cc)
        if nx.is_connected(G_undirected):
            avg_path_str = f"{nx.average_shortest_path_length(G_undirected):.4f}"
        else:
            avg_path_str = "Graph not fully connected"
        cohesion_index = (density + clustering + (lcc_size / n_nodes)) / 3.0
        summary_data.update({
            "Connected Components": f"{components:,}",
            "Largest Connected Comp": f"{lcc_size:,}",
            "LCC Proportion": f"{(lcc_size / n_nodes):.4f}",
            "Average Path Length": avg_path_str,
            "Cohesion Index": f"{cohesion_index:.4f}",
        })
        yield ("components", 0.36, "Computed connected components & cohesion.", _snapshot())
    else:
        yield ("components", 0.36, "Loaded cached connected components.", _snapshot())

    # Step 4: Louvain modularity, coverage, conductance
    louv_keys = {
        "Modularity (Louvain)",
        "Coverage (Louvain)",
        "Conductance (Louvain)",
        "Detected Communities",
    }
    if not louv_keys.issubset(summary_data.keys()):
        partition = community_louvain.best_partition(G_undirected)
        modularity = community_louvain.modularity(partition, G_undirected)
        n_communities = len(set(partition.values()))

        comm_vols: dict[int, float] = defaultdict(float)
        comm_cuts: dict[int, float] = defaultdict(float)
        internal_weight = 0.0
        total_w = 0.0
        for u, v, data in G_undirected.edges(data=True):
            w = float(data.get("weight", 1.0))
            total_w += w
            c_u, c_v = partition[u], partition[v]
            comm_vols[c_u] += w
            comm_vols[c_v] += w
            if c_u == c_v:
                internal_weight += w
            else:
                comm_cuts[c_u] += w
                comm_cuts[c_v] += w

        louvain_coverage = internal_weight / total_w if total_w > 0 else 0.0
        conductances = [comm_cuts[c] / vol if vol > 0 else 0.0 for c, vol in comm_vols.items()]
        louvain_conductance = sum(conductances) / len(conductances) if conductances else 0.0

        summary_data.update({
            "Modularity (Louvain)": f"{modularity:.4f}",
            "Coverage (Louvain)": f"{louvain_coverage:.4f}",
            "Conductance (Louvain)": f"{louvain_conductance:.4f}",
            "Detected Communities": f"{n_communities}",
        })
        yield ("louvain", 0.50, "Computed Louvain modularity & community summary.", _snapshot())
    else:
        yield ("louvain", 0.50, "Loaded cached Louvain summary.", _snapshot())

    # Step 5: Weighted In-Degree & Out-Degree
    if G.is_directed():
        indegree_dict = dict(G.in_degree(G.nodes, weight="weight"))
        outdegree_dict = dict(G.out_degree(G.nodes, weight="weight"))
    else:
        indegree_dict = dict(G.degree(G.nodes, weight="weight"))
        outdegree_dict = indegree_dict.copy()

    nx.set_node_attributes(G, indegree_dict, "indegree")
    nx.set_node_attributes(G, outdegree_dict, "outdegree")

    top_in_nodes = sorted(indegree_dict, key=indegree_dict.get, reverse=True)[:top_n]
    top_out_nodes = sorted(outdegree_dict, key=outdegree_dict.get, reverse=True)[:top_n]

    if top_actors is None or "In_Degree" not in top_actors.columns:
        top_actors = pd.DataFrame({
            "Account": top_in_nodes,
            "Followers": [G.nodes[n].get("followers_count", 0) for n in top_in_nodes],
            "In_Degree": [indegree_dict.get(n, 0) for n in top_in_nodes],
            "Betweenness": [0.0 for _ in top_in_nodes],
            "Eigenvector": [0.0 for _ in top_in_nodes],
        }).sort_values(by="In_Degree", ascending=False).reset_index(drop=True)
    if df_out is None:
        df_out = pd.DataFrame(
            [[n, outdegree_dict.get(n, 0)] for n in top_out_nodes],
            columns=["Account", "Out_Degree"],
        )
    yield ("degree", 0.62, "Computed weighted degree centralities.", _snapshot())

    # Step 6: Approximate Betweenness Centrality
    need_betweenness = (
        betweenness_k > 0
        and (
            "Betweenness" not in top_actors.columns
            or (top_actors["Betweenness"].fillna(0) == 0).all()
        )
    )
    if need_betweenness:
        k_val = min(betweenness_k, n_nodes)
        betweenness_dict = nx.betweenness_centrality(
            G_undirected, k=k_val, normalized=True, weight=None, seed=42
        )
        top_actors["Betweenness"] = [
            round(betweenness_dict.get(n, 0.0), 8) for n in top_actors["Account"]
        ]
        yield ("betweenness", 0.76, f"Computed approximate betweenness centrality (k={k_val}).", _snapshot())
    elif betweenness_k > 0:
        yield ("betweenness", 0.76, "Loaded cached betweenness centrality.", _snapshot())

    # Step 7: Eigenvector Centrality
    need_eig = (
        df_eig is None
        or "Eigenvector" not in top_actors.columns
        or (top_actors["Eigenvector"].fillna(0) == 0).all()
    )
    if need_eig:
        try:
            eigenvector_dict = nx.eigenvector_centrality(
                G_undirected, weight="weight", max_iter=eigenvector_max_iter, tol=1e-05
            )
        except nx.PowerIterationFailedConvergence:
            eigenvector_dict = {n: 0.0 for n in G.nodes()}
        top_actors["Eigenvector"] = [
            round(eigenvector_dict.get(n, 0.0), 6) for n in top_actors["Account"]
        ]
        sorted_eig = sorted(eigenvector_dict.items(), key=itemgetter(1), reverse=True)[:top_n]
        df_eig = pd.DataFrame(
            [[n, G.nodes[n].get("followers_count", 0), round(v, 6)] for n, v in sorted_eig],
            columns=["Account", "Followers", "Eigenvector_Centrality"],
        )
        yield ("eigenvector", 0.88, "Computed eigenvector centrality.", _snapshot())
    else:
        yield ("eigenvector", 0.88, "Loaded cached eigenvector centrality.", _snapshot())

    # Step 8: Closeness Centrality (optional)
    if compute_closeness and df_closeness is None:
        closeness_dict = nx.closeness_centrality(G)
        sorted_closeness = sorted(closeness_dict.items(), key=itemgetter(1), reverse=True)[:top_n]
        df_closeness = pd.DataFrame(
            [
                [node, G.nodes[node].get("followers_count", 0), round(val, 6)]
                for node, val in sorted_closeness
            ],
            columns=["Account", "Followers", "Closeness_Centrality"],
        )
        yield ("closeness", 0.96, "Computed closeness centrality.", _snapshot())

    yield ("done", 1.0, "Network Overview complete!", _snapshot())


def compute_network_overview(
    G: nx.Graph,
    betweenness_k: int = 500,
    eigenvector_max_iter: int = 5000,
    compute_closeness: bool = False,
    top_n: int = 10,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> dict:
    """Compute global network metrics, Louvain summary, and centrality rankings."""
    result: dict = {}
    for _step, pct, msg, snapshot in iter_network_overview_steps(
        G,
        betweenness_k=betweenness_k,
        eigenvector_max_iter=eigenvector_max_iter,
        compute_closeness=compute_closeness,
        top_n=top_n,
    ):
        result = snapshot
        if progress_callback:
            progress_callback(pct, msg)
    return result


def graph_to_gexf_bytes(G: nx.Graph) -> bytes:
    """Serialize a NetworkX graph to GEXF bytes for Gephi export."""
    buf = io.BytesIO()
    nx.write_gexf(G, buf)
    buf.seek(0)
    return buf.getvalue()
