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


def compute_network_overview(
    G: nx.Graph,
    betweenness_k: int = 500,
    eigenvector_max_iter: int = 5000,
    compute_closeness: bool = False,
    top_n: int = 10,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> dict:
    """Compute global network metrics, Louvain summary, and centrality rankings."""
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    if n_nodes == 0:
        raise ValueError("Graph has 0 nodes.")

    if progress_callback:
        progress_callback(0.1, "Computing basic graph statistics...")

    avg_degree = sum(dict(G.degree()).values()) / n_nodes
    density = nx.density(G)
    G_undirected = G.to_undirected() if G.is_directed() else G

    if progress_callback:
        progress_callback(0.22, "Computing average clustering coefficient...")
    clustering = nx.average_clustering(G_undirected)

    if progress_callback:
        progress_callback(0.34, "Analyzing connected components...")
    components = nx.number_connected_components(G_undirected)
    largest_cc = max(nx.connected_components(G_undirected), key=len)
    lcc_size = len(largest_cc)

    if nx.is_connected(G_undirected):
        avg_path_str = f"{nx.average_shortest_path_length(G_undirected):.4f}"
    else:
        avg_path_str = "Graph not fully connected"

    if progress_callback:
        progress_callback(0.48, "Running Louvain modularity & cohesion metrics...")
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
    cohesion_index = (density + clustering + (lcc_size / n_nodes)) / 3.0

    summary_data = {
        "Jumlah Node": f"{n_nodes:,}",
        "Jumlah Edge": f"{n_edges:,}",
        "Average Degree": f"{avg_degree:.2f}",
        "Network Density": f"{density:.6f}",
        "Readable Density": f"{density * 100:.4f}%",
        "Average Clustering Coef": f"{clustering:.4f}",
        "Connected Components": f"{components:,}",
        "Largest Connected Comp": f"{lcc_size:,}",
        "LCC Proportion": f"{(lcc_size / n_nodes):.4f}",
        "Average Path Length": avg_path_str,
        "Modularity (Louvain)": f"{modularity:.4f}",
        "Coverage (Louvain)": f"{louvain_coverage:.4f}",
        "Conductance (Louvain)": f"{louvain_conductance:.4f}",
        "Detected Communities": f"{n_communities}",
        "Cohesion Index": f"{cohesion_index:.4f}",
    }

    if progress_callback:
        progress_callback(0.62, "Computing weighted degree centralities...")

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

    # Betweenness centrality (approximate if k > 0)
    betweenness_dict: dict[str, float] = {}
    if betweenness_k > 0:
        if progress_callback:
            progress_callback(0.74, f"Computing approximate betweenness centrality (k={betweenness_k})...")
        k_val = min(betweenness_k, n_nodes)
        betweenness_dict = nx.betweenness_centrality(
            G_undirected, k=k_val, normalized=True, weight=None, seed=42
        )

    # Eigenvector centrality
    if progress_callback:
        progress_callback(0.86, "Computing eigenvector centrality...")
    try:
        eigenvector_dict = nx.eigenvector_centrality(
            G_undirected, weight="weight", max_iter=eigenvector_max_iter, tol=1e-05
        )
    except nx.PowerIterationFailedConvergence:
        eigenvector_dict = {n: 0.0 for n in G.nodes()}

    # Closeness centrality (optional, can be slow on very large graphs)
    df_closeness = None
    if compute_closeness:
        if progress_callback:
            progress_callback(0.93, "Computing closeness centrality...")
        closeness_dict = nx.closeness_centrality(G)
        sorted_closeness = sorted(closeness_dict.items(), key=itemgetter(1), reverse=True)[:top_n]
        df_closeness = pd.DataFrame(
            [
                [node, G.nodes[node].get("followers_count", 0), round(val, 6)]
                for node, val in sorted_closeness
            ],
            columns=["Account", "Followers", "Closeness_Centrality"],
        )

    top_actors = pd.DataFrame({
        "Account": top_in_nodes,
        "Followers": [G.nodes[n].get("followers_count", 0) for n in top_in_nodes],
        "In_Degree": [indegree_dict.get(n, 0) for n in top_in_nodes],
        "Betweenness": [round(betweenness_dict.get(n, 0.0), 8) for n in top_in_nodes],
        "Eigenvector": [round(eigenvector_dict.get(n, 0.0), 6) for n in top_in_nodes],
    }).sort_values(by="In_Degree", ascending=False).reset_index(drop=True)

    df_out = pd.DataFrame(
        [[n, outdegree_dict.get(n, 0)] for n in top_out_nodes],
        columns=["Account", "Out_Degree"],
    )

    sorted_eig = sorted(eigenvector_dict.items(), key=itemgetter(1), reverse=True)[:top_n]
    df_eig = pd.DataFrame(
        [[n, G.nodes[n].get("followers_count", 0), round(v, 6)] for n, v in sorted_eig],
        columns=["Account", "Followers", "Eigenvector_Centrality"],
    )

    if progress_callback:
        progress_callback(1.0, "Network Overview complete!")

    return {
        "summary": summary_data,
        "top_actors": top_actors,
        "top_outdegree": df_out,
        "top_eigenvector": df_eig,
        "top_closeness": df_closeness,
    }


def graph_to_gexf_bytes(G: nx.Graph) -> bytes:
    """Serialize a NetworkX graph to GEXF bytes for Gephi export."""
    buf = io.BytesIO()
    nx.write_gexf(G, buf)
    buf.seek(0)
    return buf.getvalue()
