"""High-resolution SNA graph visualization using K-Core filtering, ForceAtlas2, and Datashader."""

from __future__ import annotations

import io
from typing import Callable, Optional

from community import community_louvain
import datashader as ds
from datashader.bundling import connect_edges
import datashader.transfer_functions as tf
import networkx as nx
import pandas as pd
from PIL import Image

from src.community_engine import networkx_to_igraph
from src.config import COMMUNITY_PALETTE

try:
    from fa2_modified import ForceAtlas2
    HAS_FA2 = True
except ImportError:
    try:
        from fa2 import ForceAtlas2
        HAS_FA2 = True
    except ImportError:
        ForceAtlas2 = None
        HAS_FA2 = False


def parse_trial_params(k_core_label: str, algo_label: str, param_label: str) -> dict:
    """Parse a hyperparameter tuning table row into `render_sna_graph` arguments."""
    import re

    k_match = re.search(r"k=(\d+)", str(k_core_label))
    k_val = int(k_match.group(1)) if k_match else 0

    res_match = re.search(r"res=([0-9.]+)", str(param_label))
    resolution = float(res_match.group(1)) if res_match else 1.0

    trials_match = re.search(r"trials=(\d+)", str(param_label))
    infomap_trials = int(trials_match.group(1)) if trials_match else 10

    return {
        "k_core_val": k_val,
        "community_algo": str(algo_label),
        "resolution": resolution,
        "infomap_trials": infomap_trials,
    }


def render_sna_graph(
    G: nx.Graph,
    k_core_val: int = 10,
    remove_self_loops: bool = True,
    community_algo: str = "Louvain",
    resolution: float = 1.0,
    infomap_trials: int = 10,
    top_k_communities: int = 10,
    iterations: int = 300,
    scaling_ratio: float = 20.0,
    gravity: float = 0.1,
    lin_log_mode: bool = False,
    barnes_hut_optimize: bool = True,
    plot_size: int = 1200,
    bg_theme: str = "Dark (#000000)",
    node_spread_px: int = 2,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> dict:
    """Filter graph to K-Core, compute layout & communities, and render with Datashader.

    Supports `k_core_val=0` for the full unfiltered graph and community algorithms:
    `Louvain`, `Leiden`, `Leiden (modularity)`, `Leiden (CPM)`, and `Infomap`.

    Returns:
        Dictionary with:
        - `image_bytes`: PNG bytes of the rendered graph
        - `legend_df`: DataFrame of highlighted Top-K communities with colors and node counts
        - `kcore_nodes`: Number of nodes in K-Core subgraph
        - `kcore_edges`: Number of edges in K-Core subgraph
        - `kcore_graph`: The filtered K-Core NetworkX graph
        - `layout_used`: Name of layout engine used
    """
    if progress_callback:
        if k_core_val <= 0:
            progress_callback(0.08, "Preparing full graph (no K-Core filter)...")
        else:
            progress_callback(0.08, f"Filtering graph with K-Core (k={k_core_val})...")

    work = G.copy()
    if remove_self_loops:
        work.remove_edges_from(nx.selfloop_edges(work))

    G_kcore = work if k_core_val <= 0 else nx.k_core(work, k=k_core_val)
    n_nodes = G_kcore.number_of_nodes()
    n_edges = G_kcore.number_of_edges()

    if n_nodes == 0:
        raise ValueError(
            f"No nodes satisfy K-Core k={k_core_val}. Try lowering K-Core threshold (e.g., k=2 or k=3)."
        )

    if progress_callback:
        progress_callback(0.22, f"Detecting communities ({community_algo}) on {n_nodes:,} nodes...")

    G_undirected = G_kcore.to_undirected() if G_kcore.is_directed() else G_kcore
    algo_lower = community_algo.lower()

    if "leiden" in algo_lower:
        obj = "CPM" if "cpm" in algo_lower else "modularity"
        g_ig = networkx_to_igraph(G_kcore)
        part_ig = g_ig.community_leiden(
            objective_function=obj,
            weights="weight",
            resolution=resolution,
            n_iterations=-1,
        )
        partition = {name: cid for name, cid in zip(g_ig.vs["name"], part_ig.membership)}
    elif "infomap" in algo_lower:
        g_ig = networkx_to_igraph(G_kcore)
        part_ig = g_ig.community_infomap(edge_weights="weight", trials=int(infomap_trials))
        partition = {name: cid for name, cid in zip(g_ig.vs["name"], part_ig.membership)}
    else:
        partition = community_louvain.best_partition(G_undirected, resolution=resolution)

    comm_series = pd.Series(partition)
    comm_counts = comm_series.value_counts()
    top_communities = comm_counts.nlargest(top_k_communities).index.tolist()

    if progress_callback:
        progress_callback(0.40, f"Computing layout ({iterations} iterations)...")

    if HAS_FA2 and ForceAtlas2 is not None:
        try:
            forceatlas2 = ForceAtlas2(
                outboundAttractionDistribution=False,
                linLogMode=lin_log_mode,
                adjustSizes=False,
                edgeWeightInfluence=1.0,
                jitterTolerance=1.0,
                barnesHutOptimize=barnes_hut_optimize,
                barnesHutTheta=1.2,
                multiThreaded=False,
                scalingRatio=scaling_ratio,
                strongGravityMode=False,
                gravity=gravity,
                verbose=False,
            )
        except AssertionError:
            # fa2_modified does not implement linLogMode=True
            forceatlas2 = ForceAtlas2(
                outboundAttractionDistribution=False,
                linLogMode=False,
                adjustSizes=False,
                edgeWeightInfluence=1.0,
                jitterTolerance=1.0,
                barnesHutOptimize=barnes_hut_optimize,
                barnesHutTheta=1.2,
                multiThreaded=False,
                scalingRatio=scaling_ratio,
                strongGravityMode=False,
                gravity=gravity,
                verbose=False,
            )
        pos = forceatlas2.forceatlas2_networkx_layout(G_undirected, pos=None, iterations=iterations)
        layout_used = "ForceAtlas2"
    else:
        pos = nx.spring_layout(G_undirected, iterations=min(iterations, 100), seed=42)
        layout_used = "Spring Layout (ForceAtlas2 fallback)"

    if progress_callback:
        progress_callback(0.75, "Building Datashader canvas & bundling edges...")

    nodes_df = pd.DataFrame(
        {
            "x": [pos[n][0] for n in G_kcore.nodes()],
            "y": [pos[n][1] for n in G_kcore.nodes()],
            "id": list(G_kcore.nodes()),
        }
    ).set_index("id")

    nodes_df["community_id"] = nodes_df.index.map(partition)
    nodes_df["community"] = nodes_df["community_id"].apply(
        lambda x: f"Comm {x}" if x in top_communities else "Other"
    )
    nodes_df["community"] = nodes_df["community"].astype("category")

    edges_df = pd.DataFrame(
        {
            "source": [e[0] for e in G_kcore.edges()],
            "target": [e[1] for e in G_kcore.edges()],
        }
    )

    x_min, x_max = nodes_df["x"].quantile([0.005, 0.995])
    y_min, y_max = nodes_df["y"].quantile([0.005, 0.995])
    span_x = max(x_max - x_min, 1e-6)
    span_y = max(y_max - y_min, 1e-6)
    margin_x = span_x * 0.05
    margin_y = span_y * 0.05

    cvs = ds.Canvas(
        plot_width=plot_size,
        plot_height=plot_size,
        x_range=(x_min - margin_x, x_max + margin_x),
        y_range=(y_min - margin_y, y_max + margin_y),
    )

    is_dark = "Dark" in bg_theme
    edge_cmap = ["#050515", "#111133", "#222255"] if is_dark else ["#e2e8f0", "#94a3b8", "#475569"]
    other_color = "#444444" if is_dark else "#94a3b8"
    bg_rgba = (0, 0, 0, 255) if is_dark else (255, 255, 255, 255)

    if not edges_df.empty:
        edges_ds = connect_edges(nodes_df, edges_df)
        agg_edges = cvs.line(edges_ds, x="x", y="y", agg=ds.count())
        img_edges = tf.shade(agg_edges, cmap=edge_cmap, how="eq_hist")
        img_edges_pil = img_edges.to_pil()
    else:
        img_edges_pil = Image.new("RGBA", (plot_size, plot_size), (0, 0, 0, 0))

    palette = (COMMUNITY_PALETTE * ((top_k_communities // len(COMMUNITY_PALETTE)) + 1))[:top_k_communities]
    color_key = {f"Comm {cid}": color for cid, color in zip(top_communities, palette)}
    color_key["Other"] = other_color

    if progress_callback:
        progress_callback(0.90, "Shading community nodes...")

    agg_nodes = cvs.points(nodes_df, x="x", y="y", agg=ds.count_cat("community"))
    img_nodes = tf.shade(agg_nodes, color_key=color_key, how="eq_hist")
    if node_spread_px > 0:
        img_nodes = tf.spread(img_nodes, px=node_spread_px)
    img_nodes_pil = img_nodes.to_pil()

    bg = Image.new("RGBA", img_nodes_pil.size, bg_rgba)
    bg.paste(img_edges_pil, (0, 0), img_edges_pil)
    bg.paste(img_nodes_pil, (0, 0), img_nodes_pil)

    buf = io.BytesIO()
    bg.save(buf, format="PNG")
    buf.seek(0)

    legend_rows = [
        {
            "Community": f"Comm {cid}",
            "Color": color_key[f"Comm {cid}"],
            "Nodes": int(comm_counts[cid]),
        }
        for cid in top_communities
    ]
    other_count = int(len(nodes_df[nodes_df["community"] == "Other"]))
    if other_count > 0:
        legend_rows.append({"Community": "Other", "Color": other_color, "Nodes": other_count})

    if progress_callback:
        progress_callback(1.0, "SNA Graph rendered!")

    return {
        "image_bytes": buf.getvalue(),
        "legend_df": pd.DataFrame(legend_rows),
        "kcore_nodes": n_nodes,
        "kcore_edges": n_edges,
        "kcore_graph": G_kcore,
        "layout_used": layout_used,
    }
