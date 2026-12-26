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

    sm = StorageManager(creds=None, local_dir=str(tmp_path))
    assert not sm.is_drive_connected
    sm.save_bytes("hello.txt", b"world")
    assert sm.load_bytes("hello.txt") == b"world"
