"""Unit tests for PulseNet core engines."""

import io
import zipfile

import pandas as pd

from src.community_engine import run_community_detection, run_hyperparameter_tuning
from src.data_loader import extract_date_range, guess_column_mapping, load_dataset
from src.drive_storage import StorageManager, build_client_config_from_keys
from src.graph_visualizer import render_sna_graph
from src.network_engine import build_retweet_graph, compute_network_overview, graph_to_gexf_bytes
from src.wordcloud_engine import extract_and_generate_wordcloud


def _sample_df() -> pd.DataFrame:
    rows = []
    # Create a dense enough interaction graph for k-core=2
    authors = ["alice", "bob", "carol", "dave"]
    retweeters = ["u1", "u2", "u3", "u4", "u5", "u6"]
    texts = [
        "Penanganan karhutla di Kalimantan Tengah butuh aksi cepat",
        "Kabut asap karhutla makin tebal pagi ini stay safe",
        "Relawan BPBD dan BNPB padamkan titik api karhutla",
        "Edukasi cegah karhutla bersama masyarakat",
    ]
    idx = 0
    for r in retweeters:
        for a in authors:
            rows.append(
                {
                    "id_str": str(1000 + idx),
                    "created_at_x": "Thu Oct 15 04:50:11 +0000 2026",
                    "full_text": texts[idx % len(texts)],
                    "username": a,
                    "screen_name": r,
                    "followers": 5000,
                    "followers_count": 200,
                }
            )
            idx += 1
    return pd.DataFrame(rows)


def test_data_loader_csv_and_zip():
    df = _sample_df()
    # Add a duplicate row
    df_dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    csv_bytes = df_dup.to_csv(index=False).encode("utf-8")

    loaded_csv, meta_csv = load_dataset(csv_bytes, "sample.csv", deduplicate=True)
    assert meta_csv["original_rows"] == len(df) + 1
    assert meta_csv["rows"] == len(df)
    assert meta_csv["duplicates_removed"] == 1

    # ZIP test
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr("nested.csv", csv_bytes)
    loaded_zip, meta_zip = load_dataset(zip_buf.getvalue(), "sample.zip", deduplicate=True)
    assert len(loaded_zip) == len(df)
    assert meta_zip["csv_name"] == "nested.csv"

    dmin, dmax = extract_date_range(loaded_csv, "created_at_x")
    assert dmin is not None and dmax is not None
    mapping = guess_column_mapping(list(loaded_csv.columns))
    assert mapping["text"] == "full_text"
    assert mapping["source"] == "screen_name"
    assert mapping["target"] == "username"


def test_wordcloud_engine():
    df = _sample_df()
    res = extract_and_generate_wordcloud(df, text_column="full_text", wc_width=400, wc_height=200)
    assert res["image_bytes"][:8] == b"\x89PNG\r\n\x1a\n"
    assert not res["top_words_df"].empty
    assert res["unique_texts"] == 4


def test_network_and_community_and_graph():
    df = _sample_df()
    G, edges_df = build_retweet_graph(df)
    assert G.number_of_nodes() == 10
    assert G.number_of_edges() == 24
    assert not edges_df.empty

    overview = compute_network_overview(G, betweenness_k=5, compute_closeness=True, top_n=5)
    assert "Jumlah Node" in overview["summary"]
    assert not overview["top_actors"].empty
    assert overview["top_closeness"] is not None

    gexf_bytes = graph_to_gexf_bytes(G)
    assert b"<gexf" in gexf_bytes

    comp_df, dist_map = run_community_detection(G, ["Leiden", "Infomap", "Louvain"])
    assert len(comp_df) == 3
    assert set(dist_map.keys()) == {"Leiden", "Infomap", "Louvain"}

    tune_df = run_hyperparameter_tuning(
        G,
        leiden_objectives=["modularity"],
        leiden_resolutions=[1.0],
        infomap_trials=[5],
        louvain_resolutions=[1.0],
    )
    assert len(tune_df) == 3

    vis_res = render_sna_graph(G, k_core_val=2, iterations=20, plot_size=300)
    assert vis_res["image_bytes"][:8] == b"\x89PNG\r\n\x1a\n"
    assert vis_res["kcore_nodes"] > 0


def test_storage_manager_local(tmp_path):
    cfg = build_client_config_from_keys("test-id", "test-secret")
    assert cfg["installed"]["client_id"] == "test-id"

    # Legacy/default dataset folder '1'
    sm_default = StorageManager(creds=None, local_dir=str(tmp_path), dataset_id="1", fallback_id="1")
    assert not sm_default.is_drive_connected
    sm_default.save_bytes("hello.txt", b"world")
    assert sm_default.load_bytes("hello.txt") == b"world"

    # New dataset hash subfolder falls back to '1' when empty, then overrides after saving
    sm_hash = StorageManager(creds=None, local_dir=str(tmp_path), dataset_id="abc123def456", fallback_id="1")
    assert sm_hash.load_bytes("hello.txt") == b"world"  # fallback from folder '1'
    sm_hash.save_bytes("hello.txt", b"custom")
    assert sm_hash.load_bytes("hello.txt") == b"custom"
    assert sm_default.load_bytes("hello.txt") == b"world"  # folder '1' untouched

    # Nested date-range subfolder inside dataset hash folder
    sm_range = StorageManager(
        creds=None,
        local_dir=str(tmp_path),
        dataset_id="abc123def456/20260901_20260930",
        fallback_id="1",
    )
    sm_range.save_bytes("range.txt", b"filtered")
    assert sm_range.load_bytes("range.txt") == b"filtered"
    assert (tmp_path / "abc123def456" / "20260901_20260930" / "range.txt").exists()


def test_filter_by_date_range():
    from datetime import date
    from src.data_loader import filter_by_date_range

    df = pd.DataFrame(
        {
            "created_at_x": [
                "Mon Sep 01 08:00:00 +0000 2026",
                "Tue Sep 15 12:00:00 +0000 2026",
                "Thu Oct 15 04:50:11 +0000 2026",
            ],
            "val": [1, 2, 3],
        }
    )
    filtered = filter_by_date_range(df, "created_at_x", date(2026, 9, 1), date(2026, 9, 30))
    assert list(filtered["val"]) == [1, 2]


def test_incremental_network_overview():
    from src.network_engine import iter_network_overview_steps

    df = _sample_df()
    G, _ = build_retweet_graph(df)

    steps = list(iter_network_overview_steps(G, betweenness_k=5, compute_closeness=False, top_n=5))
    step_names = [s[0] for s in steps]
    assert step_names[:4] == ["basic", "clustering", "components", "louvain"]
    assert "degree" in step_names
    assert "betweenness" in step_names
    assert "eigenvector" in step_names
    assert step_names[-1] == "done"

    # Resume from partial summary (basic already computed)
    partial_summary = steps[0][3]["summary"]
    resumed_steps = list(
        iter_network_overview_steps(
            G,
            betweenness_k=5,
            compute_closeness=False,
            top_n=5,
            existing_summary=partial_summary,
        )
    )
    assert "cached" in resumed_steps[0][2].lower()
    assert resumed_steps[-1][3]["top_actors"] is not None


def test_kcore_and_custom_resolution_tuning():
    from src.community_engine import parse_number_list

    res_list = parse_number_list("0.25, 0.73, 1.0, 1.35", cast=float)
    assert res_list == [0.25, 0.73, 1.0, 1.35]

    k_list = parse_number_list("0, 2, 5", cast=int)
    assert k_list == [0, 2, 5]

    df = _sample_df()
    G, _ = build_retweet_graph(df)
    tune_df = run_hyperparameter_tuning(
        G,
        leiden_objectives=["modularity"],
        leiden_resolutions=res_list[:2],
        infomap_trials=[5],
        louvain_resolutions=[0.73],
        k_core_values=[0, 2],
    )
    assert len(tune_df) == 2 * (2 + 1 + 1)
    assert "K-Core" in tune_df.columns
    assert "Nodes" in tune_df.columns
    assert "Runtime (s)" in tune_df.columns
    assert (tune_df["Runtime (s)"] >= 0).all()
    assert set(tune_df["K-Core"].unique()) == {"Full (k=0)", "k=2"}

    # Verify trial parameter parsing and rendering with k=0 / Leiden (CPM) / Infomap
    from src.graph_visualizer import parse_trial_params

    p_leiden = parse_trial_params("k=2", "Leiden (CPM)", "res=0.73")
    assert p_leiden == {
        "k_core_val": 2,
        "community_algo": "Leiden (CPM)",
        "resolution": 0.73,
        "infomap_trials": 10,
        "lpa_trials": 5,
        "lpa_weighted": True,
        "lda_n_components": 10,
        "lda_alpha": 0.1,
        "lda_beta": 0.1,
    }
    p_info = parse_trial_params("Full (k=0)", "Infomap", "trials=20")
    assert p_info["k_core_val"] == 0 and p_info["infomap_trials"] == 20

    res_full = render_sna_graph(
        G,
        k_core_val=p_info["k_core_val"],
        community_algo=p_info["community_algo"],
        infomap_trials=p_info["infomap_trials"],
        iterations=10,
        plot_size=200,
    )
    assert res_full["image_bytes"][:8] == b"\x89PNG\r\n\x1a\n"
    assert res_full["kcore_nodes"] == 10


def test_research_engine_and_reproducibility():
    from src.reproducibility import (
        build_experiment_bundle,
        compute_dataset_hash,
        dataframe_to_latex,
    )
    from src.research_engine import (
        compute_multi_seed_stability,
        compute_pareto_front,
        compute_role_cartography,
        evaluate_null_model_baseline,
        run_nlp_ablation,
    )

    df = _sample_df()
    G, _ = build_retweet_graph(df)

    # Pareto front
    p_df = pd.DataFrame(
        [
            {"name": "A", "Modularity": 0.5, "Coverage": 0.8, "Average Conductance": 0.2},
            {"name": "B", "Modularity": 0.4, "Coverage": 0.7, "Average Conductance": 0.3},
            {"name": "C", "Modularity": 0.3, "Coverage": 0.9, "Average Conductance": 0.1},
        ]
    )
    p_out = compute_pareto_front(p_df, maximize_cols=["Modularity", "Coverage"], minimize_cols=["Average Conductance"])
    assert p_out.loc[p_out["name"] == "A", "Summary"].iloc[0].startswith("Pareto · Best Modularity")
    assert p_out.loc[p_out["name"] == "B", "Summary"].iloc[0].startswith("Dominated by #")
    assert p_out.loc[p_out["name"] == "C", "Summary"].iloc[0].startswith("Pareto · Best Coverage & Lowest Avg Conductance")

    # Null model
    nm = evaluate_null_model_baseline(G, observed_modularity=0.4, n_random=3)
    assert "z_score" in nm and "empirical_p" in nm

    # Multi-seed stability
    stb = compute_multi_seed_stability(G, algorithm="Leiden", resolution=0.75, n_runs=3)
    assert 0.0 <= stb["mean_nmi"] <= 1.0

    # Role cartography
    roles_df, roles_summary = compute_role_cartography(G)
    assert not roles_df.empty and not roles_summary.empty
    assert {"Z_Score", "Participation_Coeff", "Role"}.issubset(roles_df.columns)

    # NLP ablation
    ab_df, ab_top = run_nlp_ablation(df, text_column="full_text", max_rows=50)
    assert len(ab_df) == 4
    assert len(ab_top) == 4

    # Reproducibility bundle
    ds_hash = compute_dataset_hash(df)
    assert len(ds_hash) == 64
    tex = dataframe_to_latex(ab_df, "Ablation", "tab:ablation")
    assert "\\begin{table}" in tex
    bundle = build_experiment_bundle(
        manifest={"dataset_filename": "sample.csv", "dataset_sha256": ds_hash},
        tables={"ablation": ab_df},
        latex_tables={"ablation": tex},
    )
    assert zipfile.is_zipfile(io.BytesIO(bundle))


def test_lda_community_tuning_and_render():
    from src.graph_visualizer import parse_trial_params

    df = _sample_df()
    G, _ = build_retweet_graph(df)

    # Single-run comparison including LDA
    comp_df, dist_map = run_community_detection(
        G,
        algorithms=["Louvain", "LDA"],
        lda_n_components=3,
        lda_alpha=0.05,
        lda_beta=0.05,
        lda_max_iter=10,
    )
    assert len(comp_df) == 2
    assert "LDA" in dist_map
    assert "k=3, a=0.05, b=0.05" in comp_df["Parameter"].tolist()

    # Combined K-Core + LDA hyperparameter tuning
    tune_df = run_hyperparameter_tuning(
        G,
        leiden_objectives=["modularity"],
        leiden_resolutions=[1.0],
        infomap_trials=[],
        louvain_resolutions=[],
        k_core_values=[0, 2],
        lda_k_values=[2, 4],
        lda_alphas=[0.05],
        lda_betas=[0.05, 0.2],
        lda_max_iter=10,
    )
    # Per k-core: 1 Leiden + (2*1*2) LDA = 5 -> 10 rows total
    assert len(tune_df) == 10
    lda_rows = tune_df[tune_df["Algoritma"] == "LDA"]
    assert len(lda_rows) == 8

    # Parsing and rendering an LDA trial
    sample_row = lda_rows.iloc[0]
    parsed = parse_trial_params(sample_row["K-Core"], sample_row["Algoritma"], sample_row["Parameter"])
    assert parsed["community_algo"] == "LDA"
    assert parsed["lda_n_components"] in (2, 4)
    assert parsed["lda_alpha"] == 0.05
    assert parsed["lda_beta"] in (0.05, 0.2)

    vis = render_sna_graph(
        G,
        k_core_val=parsed["k_core_val"],
        community_algo=parsed["community_algo"],
        lda_n_components=parsed["lda_n_components"],
        lda_alpha=parsed["lda_alpha"],
        lda_beta=parsed["lda_beta"],
        lda_max_iter=10,
        iterations=10,
        plot_size=200,
    )
    assert vis["image_bytes"][:8] == b"\x89PNG\r\n\x1a\n"
    assert vis["kcore_nodes"] > 0


def test_layout_cache_and_adaptive_render(tmp_path):
    df = _sample_df()
    G, _ = build_retweet_graph(df)

    # First render computes and saves layout cache
    res1 = render_sna_graph(
        G,
        k_core_val=2,
        community_algo="Louvain",
        iterations=15,
        plot_size=250,
        use_layout_cache=True,
        cache_dir=str(tmp_path),
    )
    assert res1["layout_cached"] is False
    assert res1["image_bytes"][:8] == b"\x89PNG\r\n\x1a\n"

    # Second render reuses cached layout even with a different community algorithm
    res2 = render_sna_graph(
        G,
        k_core_val=2,
        community_algo="Leiden",
        iterations=15,
        plot_size=250,
        use_layout_cache=True,
        cache_dir=str(tmp_path),
    )
    assert res2["layout_cached"] is True
    assert "cached" in res2["layout_used"]
    assert res2["image_bytes"][:8] == b"\x89PNG\r\n\x1a\n"
    assert "community_top_nodes" in res2
    assert len(res2["community_top_nodes"]) > 0
    first_df = next(iter(res2["community_top_nodes"].values()))
    assert {"Account", "Followers", "In_Degree", "Out_Degree", "Eigenvector"}.issubset(first_df.columns)


def test_lpa_consistency_and_export_stem(tmp_path):
    from src.graph_visualizer import build_export_stem, parse_trial_params

    # Export filename stem contains algo, params, and k
    stem_louv = build_export_stem("Louvain", "res=1.0", 5)
    assert "louvain" in stem_louv and "res1.0" in stem_louv and "k5" in stem_louv
    stem_lpa = build_export_stem("LPA", "mode=weighted, trials=5", 5)
    assert "lpa" in stem_lpa and "weighted" in stem_lpa and "trials5" in stem_lpa and "k5" in stem_lpa

    df = _sample_df()
    G, _ = build_retweet_graph(df)

    # Louvain consistency between tuning and SNA graph rendering
    tune_df = run_hyperparameter_tuning(
        G,
        leiden_objectives=[],
        leiden_resolutions=[],
        infomap_trials=[],
        louvain_resolutions=[1.0],
        k_core_values=[2],
        lpa_trials=[3],
        lpa_weighted=True,
    )
    assert len(tune_df) == 2
    louv_row = tune_df[tune_df["Algoritma"] == "Louvain"].iloc[0]
    lpa_row = tune_df[tune_df["Algoritma"] == "LPA"].iloc[0]

    parsed_louv = parse_trial_params(louv_row["K-Core"], louv_row["Algoritma"], louv_row["Parameter"])
    vis_louv = render_sna_graph(
        G,
        k_core_val=parsed_louv["k_core_val"],
        community_algo=parsed_louv["community_algo"],
        resolution=parsed_louv["resolution"],
        iterations=10,
        plot_size=200,
        use_layout_cache=False,
        cache_dir=str(tmp_path),
    )
    assert vis_louv["total_communities"] == int(louv_row["Jumlah Komunitas"])
    assert "louvain" in vis_louv["export_stem"] and "k2" in vis_louv["export_stem"]

    # LPA parsing, comparison, and rendering
    comp_df, dist_map = run_community_detection(G, ["LPA"], lpa_weighted=True, lpa_trials=3)
    assert len(comp_df) == 1 and "LPA" in dist_map

    parsed_lpa = parse_trial_params(lpa_row["K-Core"], lpa_row["Algoritma"], lpa_row["Parameter"])
    assert parsed_lpa["community_algo"] == "LPA"
    assert parsed_lpa["lpa_trials"] == 3
    assert parsed_lpa["lpa_weighted"] is True

    vis_lpa = render_sna_graph(
        G,
        k_core_val=parsed_lpa["k_core_val"],
        community_algo=parsed_lpa["community_algo"],
        lpa_trials=parsed_lpa["lpa_trials"],
        lpa_weighted=parsed_lpa["lpa_weighted"],
        iterations=10,
        plot_size=200,
        use_layout_cache=False,
        cache_dir=str(tmp_path),
    )
    assert vis_lpa["total_communities"] == int(lpa_row["Jumlah Komunitas"])
    assert "lpa" in vis_lpa["export_stem"] and "k2" in vis_lpa["export_stem"]
    assert vis_lpa["image_bytes"][:8] == b"\x89PNG\r\n\x1a\n"
