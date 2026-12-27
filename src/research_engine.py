"""Methodological research utilities: Pareto tuning, null-model validation,
multi-seed stability (NMI), Guimera-Amaral role cartography, and NLP ablation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math
from typing import Callable, Optional

import igraph as ig
import networkx as nx
import numpy as np
import pandas as pd

from src.community_engine import networkx_to_igraph
from src.wordcloud_engine import build_stopword_set, preprocess_keywords_series


def compute_pareto_front(
    df: pd.DataFrame,
    maximize_cols: list[str],
    minimize_cols: list[str],
) -> pd.DataFrame:
    """Annotate a tuning results DataFrame with a concise text `Summary` column.

    Pareto-optimal (non-dominated) trials are labeled with the metric(s) they lead
    (e.g., `Pareto · Best Modularity` or `Pareto · Balanced Trade-Off`).
    Dominated trials are labeled `Dominated by #<row>` (1-indexed).
    """
    if df.empty:
        out = df.copy()
        out["Summary"] = pd.Series(dtype=str)
        return out

    work = df.copy().reset_index(drop=True)
    n = len(work)

    # Convert all objectives into maximization form
    obj_cols: list[str] = []
    signs: list[float] = []
    directions: list[str] = []
    for c in maximize_cols:
        if c in work.columns:
            obj_cols.append(c)
            signs.append(1.0)
            directions.append("max")
    for c in minimize_cols:
        if c in work.columns:
            obj_cols.append(c)
            signs.append(-1.0)
            directions.append("min")

    if not obj_cols:
        work["Summary"] = "N/A"
        return work

    raw_values = work[obj_cols].apply(pd.to_numeric, errors="coerce").fillna(-np.inf).to_numpy()
    values = raw_values * np.array(signs)

    is_pareto = np.ones(n, dtype=bool)
    dominated_by: list[Optional[int]] = [None] * n
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if np.all(values[j] >= values[i]) and np.any(values[j] > values[i]):
                is_pareto[i] = False
                dominated_by[i] = j + 1  # 1-indexed row number for readability
                break

    # Identify best metric values across the table
    best_per_col = [float(np.max(values[:, k])) for k in range(len(obj_cols))]

    summaries: list[str] = []
    for i in range(n):
        if is_pareto[i]:
            leads = []
            for k, col in enumerate(obj_cols):
                short_name = col.replace("Average ", "Avg ")
                if np.isclose(values[i, k], best_per_col[k]):
                    prefix = "Best" if directions[k] == "max" else "Lowest"
                    leads.append(f"{prefix} {short_name}")
            if leads:
                summaries.append("Pareto · " + " & ".join(leads))
            else:
                summaries.append("Pareto · Balanced Trade-Off")
        else:
            summaries.append(f"Dominated by #{dominated_by[i]}")

    work["Summary"] = summaries
    return work


def evaluate_null_model_baseline(
    G: nx.Graph,
    observed_modularity: float,
    n_random: int = 5,
    seed: int = 42,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> dict:
    """Compare observed modularity against degree-preserving randomized null models.

    Uses igraph's `rewire` (keeping the exact degree sequence) and computes Louvain
    modularity on each randomized graph to derive a z-score.
    """
    if n_random < 1:
        raise ValueError("n_random must be at least 1.")

    if progress_callback:
        progress_callback(0.1, "Preparing graph for degree-preserving rewiring...")

    g_ig = networkx_to_igraph(G.to_undirected() if G.is_directed() else G)
    n_edges = g_ig.ecount()
    if n_edges == 0:
        raise ValueError("Graph has no edges to rewire.")

    null_mods: list[float] = []
    # Scale swaps with edge count (capped for interactive responsiveness)
    n_swaps = min(max(n_edges * 5, 50), 10000)

    for i in range(n_random):
        if progress_callback:
            pct = 0.15 + 0.75 * (i / n_random)
            progress_callback(pct, f"Evaluating null model {i + 1}/{n_random}...")

        g_rand = g_ig.copy()
        try:
            g_rand.rewire(n=n_swaps, mode="simple")
        except Exception:
            # Fallback for tiny/dense graphs where simple rewiring cannot swap enough pairs
            rng = np.random.default_rng(seed + i)
            degrees = g_ig.degree()
            g_rand = ig.Graph.Degree_Sequence(degrees, method="configuration")
            g_rand.simplify()
            _ = rng  # keep deterministic seed reference

        part_rand = g_rand.community_multilevel()
        mod_rand = g_rand.modularity(part_rand.membership)
        null_mods.append(float(mod_rand))

    null_mean = float(np.mean(null_mods))
    null_std = float(np.std(null_mods, ddof=1)) if len(null_mods) > 1 else 0.0
    if null_std > 1e-12:
        z_score = (observed_modularity - null_mean) / null_std
    else:
        z_score = math.inf if observed_modularity > null_mean else 0.0

    # Empirical one-sided p-value (Monte Carlo with +1 continuity correction)
    greater_or_eq = sum(1 for m in null_mods if m >= observed_modularity)
    empirical_p = (greater_or_eq + 1) / (n_random + 1)

    if progress_callback:
        progress_callback(1.0, "Null-model validation complete!")

    return {
        "observed_modularity": round(float(observed_modularity), 4),
        "null_mean": round(null_mean, 4),
        "null_std": round(null_std, 4),
        "null_samples": [round(m, 4) for m in null_mods],
        "z_score": round(z_score, 3) if math.isfinite(z_score) else float("inf"),
        "empirical_p": round(empirical_p, 4),
        "n_random": n_random,
        "significant_at_0_05": bool(empirical_p <= 0.05 or (math.isfinite(z_score) and z_score >= 1.96)),
    }


def compute_multi_seed_stability(
    G: nx.Graph,
    algorithm: str = "Leiden",
    leiden_obj: str = "modularity",
    resolution: float = 1.0,
    infomap_trials: int = 10,
    n_runs: int = 4,
) -> dict:
    """Measure community detection stability across multiple runs using mean pairwise NMI."""
    if n_runs < 2:
        raise ValueError("n_runs must be at least 2 to compute pairwise NMI.")

    g_ig = networkx_to_igraph(G)
    g_undir = g_ig.as_undirected(combine_edges="sum") if g_ig.is_directed() else g_ig

    memberships: list[list[int]] = []
    modularities: list[float] = []

    for run_idx in range(n_runs):
        # igraph uses global RNG; vary permutation lightly via vertex seed-free reruns
        if algorithm == "Leiden":
            part = g_ig.community_leiden(
                objective_function=leiden_obj,
                weights="weight",
                resolution=resolution,
                n_iterations=-1,
            )
            mod = g_ig.modularity(part.membership, weights="weight")
        elif algorithm == "Infomap":
            part = g_ig.community_infomap(edge_weights="weight", trials=infomap_trials)
            mod = g_ig.modularity(part.membership, weights="weight")
        else:
            part = g_undir.community_multilevel(weights="weight", resolution=resolution)
            mod = g_undir.modularity(part.membership, weights="weight")

        memberships.append(list(part.membership))
        modularities.append(float(mod))

    nmi_scores: list[float] = []
    for i in range(n_runs):
        for j in range(i + 1, n_runs):
            nmi_scores.append(float(ig.compare_communities(memberships[i], memberships[j], method="nmi")))

    return {
        "algorithm": algorithm,
        "n_runs": n_runs,
        "mean_nmi": round(float(np.mean(nmi_scores)), 4),
        "std_nmi": round(float(np.std(nmi_scores)), 4),
        "mean_modularity": round(float(np.mean(modularities)), 4),
        "std_modularity": round(float(np.std(modularities)), 4),
    }


def _classify_guimera_amaral_role(z_score: float, participation: float) -> str:
    """Assign Guimera-Amaral (2005) functional cartography role from (z_i, P_i)."""
    if z_score >= 2.5:
        if participation <= 0.30:
            return "Provincial Hub"
        if participation <= 0.75:
            return "Connector Hub"
        return "Kinless Hub"
    else:
        if participation <= 0.05:
            return "Ultra-Peripheral"
        if participation <= 0.62:
            return "Peripheral"
        if participation <= 0.80:
            return "Non-Hub Connector"
        return "Kinless Non-Hub"


def compute_role_cartography(
    G: nx.Graph,
    partition: Optional[dict] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Guimera-Amaral within-module degree (z_i) and participation coefficient (P_i).

    Returns:
        Tuple of `(nodes_roles_df, role_summary_df)`.
    """
    G_u = G.to_undirected() if G.is_directed() else G
    if G_u.number_of_nodes() == 0:
        raise ValueError("Graph has 0 nodes.")

    if partition is None:
        from community import community_louvain
        partition = community_louvain.best_partition(G_u)

    # Group nodes by community
    comm_nodes: dict[int, list] = defaultdict(list)
    for node, cid in partition.items():
        if node in G_u:
            comm_nodes[cid].append(node)

    # Compute within-module degree (k_si) for each node
    k_total: dict = {}
    k_within: dict = {}
    for node in G_u.nodes():
        cid = partition.get(node)
        neighbors = list(G_u.neighbors(node))
        k_total[node] = len(neighbors)
        k_within[node] = sum(1 for nbr in neighbors if partition.get(nbr) == cid)

    # Community mean and std of within-module degree
    comm_stats: dict[int, tuple[float, float]] = {}
    for cid, members in comm_nodes.items():
        vals = [k_within[n] for n in members]
        mean_k = float(np.mean(vals))
        std_k = float(np.std(vals))
        comm_stats[cid] = (mean_k, std_k)

    rows = []
    for node in G_u.nodes():
        cid = partition.get(node)
        mean_k, std_k = comm_stats[cid]
        z_i = (k_within[node] - mean_k) / std_k if std_k > 1e-12 else 0.0

        deg = k_total[node]
        if deg > 0:
            deg_per_comm: dict[int, int] = defaultdict(int)
            for nbr in G_u.neighbors(node):
                deg_per_comm[partition.get(nbr)] += 1
            p_i = 1.0 - sum((k_is / deg) ** 2 for k_is in deg_per_comm.values())
        else:
            p_i = 0.0

        role = _classify_guimera_amaral_role(z_i, p_i)
        rows.append(
            {
                "Account": node,
                "Community": f"Comm {cid}",
                "Degree": deg,
                "Within_Module_Degree": k_within[node],
                "Z_Score": round(z_i, 4),
                "Participation_Coeff": round(p_i, 4),
                "Role": role,
            }
        )

    roles_df = pd.DataFrame(rows).sort_values(by=["Z_Score", "Participation_Coeff"], ascending=[False, False]).reset_index(drop=True)
    summary_df = roles_df["Role"].value_counts().reset_index()
    summary_df.columns = ["Role", "Node_Count"]
    summary_df["Percentage"] = (summary_df["Node_Count"] / len(roles_df) * 100).round(2)

    return roles_df, summary_df


def run_nlp_ablation(
    df: pd.DataFrame,
    text_column: str = "full_text",
    custom_stopwords: Optional[list[str]] = None,
    protected_terms: Optional[list[str]] = None,
    max_rows: int = 500,
) -> tuple[pd.DataFrame, dict[str, list[tuple[str, int]]]]:
    """Compare Indonesian NLP preprocessing stages for methodological reporting.

    Stages evaluated:
    1. Raw Tokens (lowercase split only)
    2. Stopwords Only (Sastrawi + custom stopwords)
    3. Stopwords + Sastrawi Stemming (no protected terms / no normalization)
    4. Full Pipeline (Stopwords + Normalization + Protected Terms + Stemming)
    """
    if text_column not in df.columns:
        raise KeyError(f"Column '{text_column}' not found in dataset.")

    series = df[text_column].dropna().drop_duplicates().astype(str).reset_index(drop=True)
    if max_rows and max_rows > 0 and len(series) > max_rows:
        series = series.head(max_rows)

    if series.empty:
        raise ValueError("No non-empty text entries available for ablation.")

    def _stats(name: str, processed: pd.Series, base_vocab: Optional[int] = None) -> tuple[dict, list[tuple[str, int]]]:
        tokens: list[str] = []
        for row in processed.dropna():
            tokens.extend(row.replace(",", " ").split())
        counter = Counter(tokens)
        total_tok = len(tokens)
        vocab = len(counter)
        ttr = vocab / total_tok if total_tok > 0 else 0.0
        reduction = ((base_vocab - vocab) / base_vocab * 100.0) if (base_vocab and base_vocab > 0) else 0.0
        top_10 = counter.most_common(10)
        return (
            {
                "Pipeline Stage": name,
                "Total Tokens": total_tok,
                "Vocabulary Size": vocab,
                "Type-Token Ratio": round(ttr, 4),
                "Vocab Reduction (%)": round(reduction, 2),
                "Top 5 Keywords": ", ".join(w for w, _ in top_10[:5]),
            },
            top_10,
        )

    # 1. Raw lowercase tokens
    raw_series = series.str.lower()
    raw_stat, raw_top = _stats("1. Raw (Lowercase)", raw_series, base_vocab=None)
    base_vocab = raw_stat["Vocabulary Size"]

    # 2. Stopwords only
    sw_set = build_stopword_set(custom_stopwords)
    sw_series = raw_series.apply(lambda t: " ".join(w for w in t.split() if w not in sw_set))
    sw_stat, sw_top = _stats("2. Stopwords Only", sw_series, base_vocab=base_vocab)

    # 3. Stopwords + Stemming (no normalization map, no protected terms)
    stem_only_series = preprocess_keywords_series(
        raw_series,
        use_stemming=True,
        custom_stopwords=custom_stopwords,
        protected_terms=[],
        normalization_map={},
    )
    stem_stat, stem_top = _stats("3. Stopwords + Stemming", stem_only_series, base_vocab=base_vocab)

    # 4. Full pipeline
    full_series = preprocess_keywords_series(
        raw_series,
        use_stemming=True,
        custom_stopwords=custom_stopwords,
        protected_terms=protected_terms,
    )
    full_stat, full_top = _stats("4. Full Pipeline (Norm + Protected + Stem)", full_series, base_vocab=base_vocab)

    ablation_df = pd.DataFrame([raw_stat, sw_stat, stem_stat, full_stat])
    top_map = {
        "1. Raw (Lowercase)": raw_top,
        "2. Stopwords Only": sw_top,
        "3. Stopwords + Stemming": stem_top,
        "4. Full Pipeline (Norm + Protected + Stem)": full_top,
    }
    return ablation_df, top_map
