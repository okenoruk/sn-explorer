"""High-resolution SNA graph visualization using K-Core filtering, ForceAtlas2, and Datashader."""

from __future__ import annotations

import hashlib
import io
import os
import re
from typing import Callable, Optional

import datashader as ds
from datashader.bundling import connect_edges
import datashader.transfer_functions as tf
import networkx as nx
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src.community_engine import (
    DEFAULT_COMMUNITY_SEED,
    networkx_to_igraph,
    run_lda_partition,
    run_lpa_partition,
    set_igraph_seed,
)
from src.config import COMMUNITY_PALETTE, COMMUNITY_PALETTE_LIGHT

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


def _hex_to_rgba(hex_color: str, alpha: int = 255) -> tuple[int, int, int, int]:
    """Convert a '#RRGGBB' hex color string to an RGBA tuple."""
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (128, 128, 128, alpha)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)


def _load_label_font(size: int):
    """Load a crisp TrueType font for node labels, falling back cleanly."""
    candidates = [
        "arialbd.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "DejaVuSans.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _build_curved_edges_df(
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    curvature: float = 0.18,
    n_segments: int = 10,
) -> pd.DataFrame:
    """Generate NaN-separated quadratic Bézier curve polylines for Datashader."""
    src_x = nodes_df.loc[edges_df["source"], "x"].to_numpy(dtype=np.float64)
    src_y = nodes_df.loc[edges_df["source"], "y"].to_numpy(dtype=np.float64)
    dst_x = nodes_df.loc[edges_df["target"], "x"].to_numpy(dtype=np.float64)
    dst_y = nodes_df.loc[edges_df["target"], "y"].to_numpy(dtype=np.float64)
    # Use target community so radial fans around hubs share the hub's color
    comm_vals = nodes_df.loc[edges_df["target"], "community"].astype(str).to_numpy()

    dx = dst_x - src_x
    dy = dst_y - src_y
    cx = (src_x + dst_x) * 0.5 - dy * curvature
    cy = (src_y + dst_y) * 0.5 + dx * curvature

    t = np.linspace(0.0, 1.0, n_segments + 1)[None, :]  # (1, S+1)
    omt = 1.0 - t

    xs = (omt ** 2) * src_x[:, None] + 2.0 * omt * t * cx[:, None] + (t ** 2) * dst_x[:, None]
    ys = (omt ** 2) * src_y[:, None] + 2.0 * omt * t * cy[:, None] + (t ** 2) * dst_y[:, None]

    n_edges = len(edges_df)
    nan_col = np.full((n_edges, 1), np.nan)
    xs_sep = np.hstack([xs, nan_col]).ravel()
    ys_sep = np.hstack([ys, nan_col]).ravel()
    comm_sep = np.repeat(comm_vals, n_segments + 2)

    df_curves = pd.DataFrame({"x": xs_sep, "y": ys_sep, "community": comm_sep})
    df_curves["community"] = df_curves["community"].astype("category")
    return df_curves


def build_export_stem(
    algo_label: str,
    param_label: str,
    k_core_val: int,
) -> str:
    """Build a filesystem-safe stem containing algorithm, parameters, and K-Core value.

    Example: `louvain_res1.0_k5`, `leiden_modularity_res0.75_k1`, `lpa_weighted_trials5_k5`.
    """
    def _slug(text: str) -> str:
        s = str(text).strip().lower()
        s = s.replace("(", "_").replace(")", "").replace("=", "").replace(",", "_")
        s = re.sub(r"[^a-z0-9._-]+", "_", s)
        s = re.sub(r"_+", "_", s).strip("_")
        return s

    parts = [_slug(algo_label)]
    if param_label and str(param_label).strip():
        parts.append(_slug(param_label))
    parts.append(f"k{int(k_core_val)}")
    return "_".join(p for p in parts if p)


def parse_trial_params(k_core_label: str, algo_label: str, param_label: str) -> dict:
    """Parse a hyperparameter tuning table row into `render_sna_graph` arguments."""
    k_match = re.search(r"k=(\d+)", str(k_core_label))
    k_val = int(k_match.group(1)) if k_match else 0

    res_match = re.search(r"res=([0-9.]+)", str(param_label))
    resolution = float(res_match.group(1)) if res_match else 1.0

    trials_match = re.search(r"trials=(\d+)", str(param_label))
    parsed_trials = int(trials_match.group(1)) if trials_match else 10

    mode_match = re.search(r"mode=(weighted|unweighted)", str(param_label), re.IGNORECASE)
    lpa_weighted = (mode_match.group(1).lower() == "weighted") if mode_match else True

    lda_k_match = re.search(r"k=(\d+)", str(param_label))
    lda_a_match = re.search(r"a=([0-9.]+)", str(param_label))
    lda_b_match = re.search(r"b=([0-9.]+)", str(param_label))

    return {
        "k_core_val": k_val,
        "community_algo": str(algo_label),
        "resolution": resolution,
        "infomap_trials": parsed_trials,
        "lpa_trials": parsed_trials if "lpa" in str(algo_label).lower() else 5,
        "lpa_weighted": lpa_weighted,
        "lda_n_components": int(lda_k_match.group(1)) if lda_k_match else 10,
        "lda_alpha": float(lda_a_match.group(1)) if lda_a_match else 0.1,
        "lda_beta": float(lda_b_match.group(1)) if lda_b_match else 0.1,
    }


def _layout_cache_path(
    cache_dir: str,
    k_core_val: int,
    n_nodes: int,
    n_edges: int,
    iterations: int,
    scaling_ratio: float,
    gravity: float,
    lin_log_mode: bool,
) -> str:
    """Build a deterministic cache file path for a graph's layout coordinates."""
    key = f"k={k_core_val}|n={n_nodes}|e={n_edges}|it={iterations}|s={scaling_ratio:.2f}|g={gravity:.3f}|ll={int(lin_log_mode)}"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
    layouts_dir = os.path.join(cache_dir, "layouts")
    os.makedirs(layouts_dir, exist_ok=True)
    return os.path.join(layouts_dir, f"layout_k{k_core_val}_{digest}.csv")


def compute_adaptive_layout_params(n_nodes: int, n_edges: int) -> dict:
    """Automatically choose ForceAtlas2 iterations, spacing, and node/edge sizing."""
    if n_nodes < 200:
        return {
            "iterations": 300,
            "scaling_ratio": 12.0,
            "gravity": 0.20,
            "min_node_r": 2.5,
            "max_node_r": 16.0,
            "edge_min_alpha": 70,
            "bezier_segments": 10,
        }
    if n_nodes < 1500:
        return {
            "iterations": 300,
            "scaling_ratio": 35.0,
            "gravity": 0.06,
            "min_node_r": 1.6,
            "max_node_r": 18.0,
            "edge_min_alpha": 45,
            "bezier_segments": 10,
        }
    if n_nodes < 5000:
        return {
            "iterations": 250,
            "scaling_ratio": 65.0,
            "gravity": 0.03,
            "min_node_r": 1.1,
            "max_node_r": 20.0,
            "edge_min_alpha": 28,
            "bezier_segments": 8,
        }
    if n_nodes < 20000:
        return {
            "iterations": 180,
            "scaling_ratio": 90.0,
            "gravity": 0.02,
            "min_node_r": 0.9,
            "max_node_r": 22.0,
            "edge_min_alpha": 22,
            "bezier_segments": 6,
        }
    return {
        "iterations": 100,
        "scaling_ratio": 110.0,
        "gravity": 0.02,
        "min_node_r": 0.8,
        "max_node_r": 22.0,
        "edge_min_alpha": 18,
        "bezier_segments": 4,
    }


def render_sna_graph(
    G: nx.Graph,
    k_core_val: int = 10,
    remove_self_loops: bool = True,
    community_algo: str = "Louvain",
    resolution: float = 1.0,
    infomap_trials: int = 10,
    lpa_trials: int = 5,
    lpa_weighted: bool = True,
    lda_n_components: int = 10,
    lda_alpha: float = 0.1,
    lda_beta: float = 0.1,
    lda_max_iter: int = 15,
    seed: int = DEFAULT_COMMUNITY_SEED,
    top_k_communities: int = 10,
    iterations: Optional[int] = None,
    scaling_ratio: Optional[float] = None,
    gravity: Optional[float] = None,
    lin_log_mode: bool = False,
    barnes_hut_optimize: bool = True,
    plot_size: int = 1200,
    bg_theme: str = "Light (#FFFFFF)",
    node_spread_px: int = 2,
    show_labels: bool = True,
    max_labels: int = 60,
    curved_edges: bool = True,
    edge_curvature: float = 0.18,
    color_edges_by_community: bool = True,
    clip_outliers: bool = True,
    use_layout_cache: bool = True,
    cache_dir: str = "./storage",
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> dict:
    """Filter graph to K-Core, compute layout & communities, and render with Datashader.

    Uses the exact same `igraph` community detection routines and deterministic seed as
    `src.community_engine` so community counts match hyperparameter tuning results.

    Supports `k_core_val=0` for the full unfiltered graph and community algorithms:
    `Louvain`, `Leiden`, `Leiden (modularity)`, `Leiden (CPM)`, `Infomap`, `LPA`, and `LDA`.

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
    g_ig = networkx_to_igraph(G_kcore)
    g_ig_undirected = g_ig.as_undirected(combine_edges="sum") if g_ig.is_directed() else g_ig
    algo_lower = community_algo.lower()

    set_igraph_seed(seed)
    if "leiden" in algo_lower:
        obj = "CPM" if "cpm" in algo_lower else "modularity"
        part_ig = g_ig.community_leiden(
            objective_function=obj,
            weights="weight",
            resolution=resolution,
            n_iterations=-1,
        )
        partition = {name: cid for name, cid in zip(g_ig.vs["name"], part_ig.membership)}
        param_desc = f"res={resolution}"
    elif "infomap" in algo_lower:
        part_ig = g_ig.community_infomap(edge_weights="weight", trials=int(infomap_trials))
        partition = {name: cid for name, cid in zip(g_ig.vs["name"], part_ig.membership)}
        param_desc = f"trials={int(infomap_trials)}"
    elif "lpa" in algo_lower:
        part_ig = run_lpa_partition(
            g_ig_undirected,
            use_weights=lpa_weighted,
            trials=lpa_trials,
            seed=seed,
        )
        partition = {name: cid for name, cid in zip(g_ig_undirected.vs["name"], part_ig.membership)}
        mode_str = "weighted" if lpa_weighted else "unweighted"
        param_desc = f"mode={mode_str}, trials={int(lpa_trials)}"
    elif "lda" in algo_lower:
        part_ig = run_lda_partition(
            g_ig_undirected,
            n_components=lda_n_components,
            alpha=lda_alpha,
            beta=lda_beta,
            max_iter=lda_max_iter,
            random_state=seed,
        )
        partition = {name: cid for name, cid in zip(g_ig_undirected.vs["name"], part_ig.membership)}
        param_desc = f"k={lda_n_components}, a={lda_alpha}, b={lda_beta}"
    else:  # Louvain — matches community_engine.py (igraph multilevel with summed edge weights)
        part_ig = g_ig_undirected.community_multilevel(weights="weight", resolution=resolution)
        partition = {name: cid for name, cid in zip(g_ig_undirected.vs["name"], part_ig.membership)}
        param_desc = f"res={resolution}"

    comm_series = pd.Series(partition)
    comm_counts = comm_series.value_counts()
    top_communities = comm_counts.nlargest(top_k_communities).index.tolist()

    # Resolve adaptive defaults based on graph size/density
    auto_params = compute_adaptive_layout_params(n_nodes, n_edges)
    used_iterations = int(iterations) if iterations is not None else int(auto_params["iterations"])
    used_scaling = float(scaling_ratio) if scaling_ratio is not None else auto_params["scaling_ratio"]
    used_gravity = float(gravity) if gravity is not None else auto_params["gravity"]
    n_segments = 4 if n_edges > 150000 else int(auto_params["bezier_segments"])

    layout_cached = False
    pos: Optional[dict] = None
    cache_path = _layout_cache_path(
        cache_dir=cache_dir,
        k_core_val=k_core_val,
        n_nodes=n_nodes,
        n_edges=n_edges,
        iterations=used_iterations,
        scaling_ratio=used_scaling,
        gravity=used_gravity,
        lin_log_mode=lin_log_mode,
    )

    if use_layout_cache and os.path.exists(cache_path):
        try:
            cached_df = pd.read_csv(cache_path)
            if {"id", "x", "y"}.issubset(cached_df.columns):
                cached_pos = {
                    row_id: (float(rx), float(ry))
                    for row_id, rx, ry in zip(cached_df["id"], cached_df["x"], cached_df["y"])
                }
                if all(n in cached_pos for n in G_kcore.nodes()):
                    pos = cached_pos
                    layout_cached = True
                    layout_used = "ForceAtlas2 (cached)" if HAS_FA2 else "Cached Layout"
                    if progress_callback:
                        progress_callback(0.70, f"Loaded cached layout ({n_nodes:,} nodes)...")
        except Exception:
            pos = None

    if pos is None:
        if progress_callback:
            progress_callback(
                0.40,
                f"Computing layout ({used_iterations} iterations, scaling={used_scaling:.0f}, gravity={used_gravity:.2f})...",
            )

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
                    scalingRatio=used_scaling,
                    strongGravityMode=False,
                    gravity=used_gravity,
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
                    scalingRatio=used_scaling,
                    strongGravityMode=False,
                    gravity=used_gravity,
                    verbose=False,
                )
            pos = forceatlas2.forceatlas2_networkx_layout(G_undirected, pos=None, iterations=used_iterations)
            layout_used = "ForceAtlas2"
        else:
            pos = nx.spring_layout(G_undirected, iterations=min(used_iterations, 100), seed=42)
            layout_used = "Spring Layout (ForceAtlas2 fallback)"

        # Persist layout immediately so subsequent style/algorithm renders finish in seconds
        if use_layout_cache:
            try:
                pd.DataFrame(
                    {
                        "id": list(G_kcore.nodes()),
                        "x": [pos[n][0] for n in G_kcore.nodes()],
                        "y": [pos[n][1] for n in G_kcore.nodes()],
                    }
                ).to_csv(cache_path, index=False)
            except Exception:
                pass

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

    if clip_outliers:
        # Frame around the Largest Connected Component so isolated floating specks
        # never zoom out the entire canvas into empty whitespace.
        comps = list(nx.connected_components(G_undirected))
        if comps:
            lcc_nodes = max(comps, key=len)
            frame_df = nodes_df.loc[nodes_df.index.isin(lcc_nodes)]
        else:
            frame_df = nodes_df
        x_min, x_max = frame_df["x"].quantile([0.01, 0.99])
        y_min, y_max = frame_df["y"].quantile([0.01, 0.99])
    else:
        x_min, x_max = float(nodes_df["x"].min()), float(nodes_df["x"].max())
        y_min, y_max = float(nodes_df["y"].min()), float(nodes_df["y"].max())

    span_x = max(x_max - x_min, 1e-6)
    span_y = max(y_max - y_min, 1e-6)
    # Use a square viewport centered on the content so the graph fills the canvas without distortion
    half_span = max(span_x, span_y) * 0.56
    cx = (x_min + x_max) * 0.5
    cy = (y_min + y_max) * 0.5
    x_min, x_max = cx - half_span, cx + half_span
    y_min, y_max = cy - half_span, cy + half_span
    margin_x = 0.0
    margin_y = 0.0

    cvs = ds.Canvas(
        plot_width=plot_size,
        plot_height=plot_size,
        x_range=(x_min - margin_x, x_max + margin_x),
        y_range=(y_min - margin_y, y_max + margin_y),
    )

    is_dark = "Dark" in bg_theme
    edge_cmap = ["#050515", "#111133", "#222255"] if is_dark else ["#e2e8f0", "#cbd5e1", "#64748b"]
    other_color = "#555555" if is_dark else "#B0B8C1"
    bg_rgba = (0, 0, 0, 255) if is_dark else (255, 255, 255, 255)

    active_palette = COMMUNITY_PALETTE if is_dark else COMMUNITY_PALETTE_LIGHT
    palette = (active_palette * ((top_k_communities // len(active_palette)) + 1))[:top_k_communities]
    color_key = {f"Comm {cid}": color for cid, color in zip(top_communities, palette)}
    color_key["Other"] = other_color

    # Compute node degrees for sizing nodes and scaling label fonts
    if G_kcore.is_directed():
        deg_dict = dict(G_kcore.in_degree(weight="weight"))
    else:
        deg_dict = dict(G_kcore.degree(weight="weight"))
    nodes_df["degree"] = nodes_df.index.map(lambda n: float(deg_dict.get(n, 0.0)))
    max_deg = max(float(nodes_df["degree"].max()), 1.0)

    if not edges_df.empty:
        edge_min_alpha = auto_params["edge_min_alpha"]
        if curved_edges and edge_curvature > 0:
            edges_ds = _build_curved_edges_df(
                nodes_df,
                edges_df,
                curvature=edge_curvature,
                n_segments=n_segments,
            )
            if color_edges_by_community:
                agg_edges = cvs.line(edges_ds, x="x", y="y", agg=ds.count_cat("community"))
                img_edges = tf.shade(agg_edges, color_key=color_key, how="log", min_alpha=edge_min_alpha)
            else:
                agg_edges = cvs.line(edges_ds, x="x", y="y", agg=ds.count())
                img_edges = tf.shade(agg_edges, cmap=edge_cmap, how="log", min_alpha=edge_min_alpha)
        else:
            edges_ds = connect_edges(nodes_df, edges_df)
            agg_edges = cvs.line(edges_ds, x="x", y="y", agg=ds.count())
            img_edges = tf.shade(agg_edges, cmap=edge_cmap, how="log", min_alpha=edge_min_alpha)
        img_edges_pil = img_edges.to_pil()
    else:
        img_edges_pil = Image.new("RGBA", (plot_size, plot_size), (0, 0, 0, 0))

    if progress_callback:
        progress_callback(0.86, "Rendering degree-scaled nodes...")

    # Coordinate mapping from layout space -> pixel space
    x0, x1 = x_min - margin_x, x_max + margin_x
    y0, y1 = y_min - margin_y, y_max + margin_y
    dx_range = max(x1 - x0, 1e-6)
    dy_range = max(y1 - y0, 1e-6)

    def _to_px(x_val: float, y_val: float) -> tuple[float, float]:
        px = (x_val - x0) / dx_range * (plot_size - 1)
        py = (1.0 - (y_val - y0) / dy_range) * (plot_size - 1)
        return px, py

    bg = Image.new("RGBA", (plot_size, plot_size), bg_rgba)
    bg.paste(img_edges_pil, (0, 0), img_edges_pil)

    # Hybrid node drawing: Datashader for fast bulk background nodes, PIL for crisp hubs
    base_min_r = max(0.8, auto_params["min_node_r"] + max(0, node_spread_px - 2) * 0.6)
    base_max_r = max(14.0, auto_params["max_node_r"] * (plot_size / 1200.0))
    border_rgba = (15, 23, 42, 140) if is_dark else (255, 255, 255, 190)

    norms = np.sqrt(np.maximum(nodes_df["degree"].to_numpy(dtype=np.float64), 0.0) / max_deg)
    nodes_df["radius"] = base_min_r + norms * (base_max_r - base_min_r)

    small_mask = nodes_df["radius"] < 3.0
    small_nodes = nodes_df[small_mask]
    hub_nodes = nodes_df[~small_mask].sort_values(by="degree", ascending=True)

    if not small_nodes.empty:
        agg_small = cvs.points(small_nodes, x="x", y="y", agg=ds.count_cat("community"))
        img_small = tf.shade(agg_small, color_key=color_key, how="eq_hist", min_alpha=150)
        if base_min_r >= 1.5:
            img_small = tf.spread(img_small, px=1)
        img_small_pil = img_small.to_pil()
        bg.paste(img_small_pil, (0, 0), img_small_pil)

    node_layer = Image.new("RGBA", (plot_size, plot_size), (0, 0, 0, 0))
    draw_nodes = ImageDraw.Draw(node_layer)
    for _node_id, row in hub_nodes.iterrows():
        px, py = _to_px(float(row["x"]), float(row["y"]))
        radius = float(row["radius"])
        fill_rgba = _hex_to_rgba(color_key.get(str(row["community"]), other_color), alpha=220)
        draw_nodes.ellipse(
            [px - radius, py - radius, px + radius, py + radius],
            fill=fill_rgba,
            outline=border_rgba if radius >= 5.0 else None,
            width=1,
        )

    bg.paste(node_layer, (0, 0), node_layer)

    # Draw high-contrast degree-scaled node labels with halo stroke & overlap avoidance
    if show_labels and max_labels > 0:
        if progress_callback:
            progress_callback(0.93, "Placing degree-scaled node labels...")

        label_layer = Image.new("RGBA", (plot_size, plot_size), (0, 0, 0, 0))
        draw_labels = ImageDraw.Draw(label_layer)

        # Contrasting text + halo stroke so labels never blend into bg or node colors
        text_color = (248, 250, 252, 255) if is_dark else (15, 23, 42, 255)
        halo_color = (0, 0, 0, 240) if is_dark else (255, 255, 255, 240)

        min_font = max(9, int(plot_size * 0.008))
        max_font = max(24, int(plot_size * 0.028))
        font_cache: dict[int, object] = {}

        def _get_font(sz: int):
            if sz not in font_cache:
                font_cache[sz] = _load_label_font(sz)
            return font_cache[sz]

        placed_boxes: list[tuple[float, float, float, float]] = []
        top_label_nodes = nodes_df.sort_values(by="degree", ascending=False).head(int(max_labels))

        for node_id, row in top_label_nodes.iterrows():
            px, py = _to_px(float(row["x"]), float(row["y"]))
            norm = np.sqrt(max(float(row["degree"]), 0.0) / max_deg)
            font_size = int(round(min_font + norm * (max_font - min_font)))
            font = _get_font(font_size)
            label = str(node_id)
            stroke_w = 3 if font_size >= 16 else 2

            bbox = draw_labels.textbbox((px, py), label, font=font, anchor="mm", stroke_width=stroke_w)
            pad = 2
            cand_box = (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad)

            # Skip if overlapping an already-placed higher-degree label
            overlaps = False
            for bx0, by0, bx1, by1 in placed_boxes:
                if not (cand_box[2] < bx0 or cand_box[0] > bx1 or cand_box[3] < by0 or cand_box[1] > by1):
                    overlaps = True
                    break
            if overlaps:
                continue

            draw_labels.text(
                (px, py),
                label,
                font=font,
                fill=text_color,
                anchor="mm",
                stroke_width=stroke_w,
                stroke_fill=halo_color,
            )
            placed_boxes.append(cand_box)

        bg.paste(label_layer, (0, 0), label_layer)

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

    # Compute Top-10 nodes per community (followers + degree & eigenvector centrality)
    if G_kcore.is_directed():
        in_deg_map = dict(G_kcore.in_degree(weight="weight"))
        out_deg_map = dict(G_kcore.out_degree(weight="weight"))
    else:
        in_deg_map = dict(G_kcore.degree(weight="weight"))
        out_deg_map = in_deg_map

    try:
        eig_map = nx.eigenvector_centrality(G_undirected, weight="weight", max_iter=500, tol=1e-04)
    except Exception:
        eig_map = {}

    community_top_nodes: dict[str, pd.DataFrame] = {}
    for cid in top_communities:
        comm_label = f"Comm {cid}"
        members_df = nodes_df[nodes_df["community"] == comm_label].sort_values(by="degree", ascending=False).head(10)
        rows = []
        for node_id in members_df.index:
            node_attr = G_kcore.nodes[node_id]
            rows.append(
                {
                    "Account": str(node_id),
                    "Followers": int(node_attr.get("followers_count", 0) or 0),
                    "In_Degree": int(round(float(in_deg_map.get(node_id, 0)))),
                    "Out_Degree": int(round(float(out_deg_map.get(node_id, 0)))),
                    "Eigenvector": round(float(eig_map.get(node_id, 0.0)), 6),
                }
            )
        community_top_nodes[comm_label] = pd.DataFrame(rows)

    if other_count > 0:
        other_members = nodes_df[nodes_df["community"] == "Other"].sort_values(by="degree", ascending=False).head(10)
        other_rows = []
        for node_id in other_members.index:
            node_attr = G_kcore.nodes[node_id]
            other_rows.append(
                {
                    "Account": str(node_id),
                    "Followers": int(node_attr.get("followers_count", 0) or 0),
                    "In_Degree": int(round(float(in_deg_map.get(node_id, 0)))),
                    "Out_Degree": int(round(float(out_deg_map.get(node_id, 0)))),
                    "Eigenvector": round(float(eig_map.get(node_id, 0.0)), 6),
                }
            )
        community_top_nodes["Other"] = pd.DataFrame(other_rows)

    if progress_callback:
        progress_callback(1.0, "SNA Graph rendered!")

    export_stem = build_export_stem(community_algo, param_desc, k_core_val)

    return {
        "image_bytes": buf.getvalue(),
        "legend_df": pd.DataFrame(legend_rows),
        "community_top_nodes": community_top_nodes,
        "total_communities": int(len(comm_counts)),
        "export_stem": export_stem,
        "algo_label": str(community_algo),
        "param_label": param_desc,
        "k_core_val": int(k_core_val),
        "kcore_nodes": n_nodes,
        "kcore_edges": n_edges,
        "kcore_graph": G_kcore,
        "layout_used": f"{layout_used} (iter={used_iterations}, scaling={used_scaling:.0f}, gravity={used_gravity:.2f})",
        "layout_cached": layout_cached,
    }
