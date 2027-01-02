"""PulseNet — Social Network & Topic Explorer (Streamlit Application)."""

from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timedelta

import pandas as pd
import plotly.express as px
import streamlit as st

from src.community_engine import (
    parse_number_list,
    run_community_detection,
    run_hyperparameter_tuning,
)
from src.config import (
    APP_ICON,
    APP_NAME,
    APP_TAGLINE,
    DEFAULT_CUSTOM_STOPWORDS,
    DEFAULT_DRIVE_FOLDER_NAME,
    DEFAULT_PROTECTED_TERMS,
)
from src.data_loader import (
    extract_date_range,
    filter_by_date_range,
    guess_column_mapping,
    list_csv_in_zip,
    load_dataset,
)
from src.drive_storage import StorageManager
from src.graph_visualizer import HAS_FA2, parse_trial_params, render_sna_graph
from src.network_engine import (
    build_retweet_graph,
    compute_network_overview,
    graph_to_gexf_bytes,
    iter_network_overview_steps,
)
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
from src.ui_components import (
    inject_custom_css,
    render_kpi_grid,
    run_with_progress,
    show_community_top_nodes_modal,
    show_dataset_config_modal,
    show_drive_dataset_modal,
    show_google_auth_modal,
    show_load_tuning_modal,
)
from src.wordcloud_engine import extract_and_generate_wordcloud


st.set_page_config(
    page_title=f"{APP_NAME} — {APP_TAGLINE}",
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_custom_css()


def _create_demo_dataset(n_rows: int = 400) -> tuple[pd.DataFrame, dict]:
    """Generate a synthetic retweet dataset so users can explore PulseNet immediately."""
    random.seed(42)
    authors = [f"author_{i}" for i in range(1, 16)]
    retweeters = [f"user_{i}" for i in range(1, 80)]
    sample_texts = [
        "Penanganan karhutla di Kalimantan Tengah butuh aksi cepat dan koordinasi BPBD",
        "Kabut asap karhutla makin tebal pagi ini, stay safe untuk semua warga sekitar",
        "Relawan dan tim BNPB terus berupaya memadamkan titik api karhutla di lahan gambut",
        "Edukasi cegah karhutla harus dimulai dari masyarakat dan pemerintah daerah",
        "Pantauan satelit BMKG menunjukkan peningkatan hotspot di beberapa wilayah",
        "Turut duka bagi warga terdampak asap, semoga hujan segera turun meredakan karhutla",
    ]
    base_time = datetime(2026, 9, 1, 8, 0, 0)
    rows = []
    for i in range(n_rows):
        author = random.choices(authors, weights=[15 - j for j in range(15)], k=1)[0]
        retweeter = random.choice(retweeters)
        ts = (base_time + timedelta(hours=i * 2)).strftime("%a %b %d %H:%M:%S +0000 %Y")
        rows.append(
            {
                "id_str": str(2100000000000 + (i // 3)),
                "created_at_x": ts,
                "full_text": random.choice(sample_texts),
                "username": author,
                "screen_name": retweeter,
                "followers": random.randint(1000, 50000),
                "followers_count": random.randint(50, 5000),
            }
        )
    df = pd.DataFrame(rows)
    meta = {
        "filename": "demo_karhutla_retweets.csv",
        "csv_name": "demo_karhutla_retweets.csv",
        "original_rows": len(df),
        "rows": len(df),
        "duplicates_removed": 0,
        "columns": len(df.columns),
        "column_names": list(df.columns),
    }
    return df, meta


def _get_storage_manager() -> StorageManager:
    return StorageManager(
        creds=st.session_state.get("gdrive_creds"),
        drive_folder_name=st.session_state.get("gdrive_folder", DEFAULT_DRIVE_FOLDER_NAME),
        dataset_id=st.session_state.get("dataset_id", "1"),
        fallback_id="1",
    )


def _compute_file_hash(file_bytes: bytes) -> str:
    """Return a short deterministic SHA-256 hash prefix for dataset storage folder isolation."""
    return hashlib.sha256(file_bytes).hexdigest()[:16]


def _load_uploaded_bytes(
    file_bytes: bytes,
    filename: str,
    dedup_enabled: bool = True,
    selected_member: str | None = None,
    open_modal: bool = True,
) -> None:
    """Parse raw CSV/ZIP bytes into session state, set hash-based storage ID, and trigger config modal."""
    members = list_csv_in_zip(file_bytes) if filename.lower().endswith(".zip") else []
    chosen_member = selected_member if selected_member in members else (members[0] if members else None)

    df_loaded, meta_loaded = run_with_progress(
        "Loading dataset",
        lambda cb: load_dataset(
            file_bytes,
            filename,
            selected_csv_in_zip=chosen_member,
            deduplicate=dedup_enabled,
            progress_callback=cb,
        ),
    )
    dataset_hash = _compute_file_hash(file_bytes)
    col_map_auto = guess_column_mapping(meta_loaded["column_names"])
    d_min, d_max = (None, None)
    if col_map_auto.get("created_at"):
        d_min, d_max = extract_date_range(df_loaded, col_map_auto["created_at"])

    st.session_state["df_full"] = df_loaded
    st.session_state["df"] = df_loaded
    st.session_state["meta"] = meta_loaded
    st.session_state["dataset_hash"] = dataset_hash
    st.session_state["dataset_id"] = dataset_hash
    st.session_state["date_bounds"] = (d_min, d_max)
    st.session_state["selected_date_range"] = None
    st.session_state["raw_file_bytes"] = file_bytes
    st.session_state["raw_file_name"] = filename
    st.session_state["zip_members"] = members
    st.session_state["selected_zip_member"] = chosen_member
    st.session_state["dedup_enabled"] = dedup_enabled
    st.session_state["loaded_file_sig"] = (dataset_hash, filename, chosen_member, dedup_enabled)
    st.session_state["col_map"] = col_map_auto
    st.session_state["graph_cache_key"] = None
    # Reset stale outputs from previous dataset
    for stale_key in ("wc_res", "overview_res", "comm_comp_df", "comm_dist_map", "df_tune", "graph_res", "last_rendered_trial"):
        st.session_state.pop(stale_key, None)
    if open_modal:
        st.session_state["open_dataset_cfg_modal"] = True


def _apply_dataset_config(
    new_dedup: bool,
    new_map: dict,
    chosen_member: str | None,
    new_date_range: tuple | None = None,
) -> None:
    """Apply deduplication, ZIP member, date range, and column mapping changes from the modal."""
    prev_dedup = st.session_state.get("dedup_enabled", True)
    prev_member = st.session_state.get("selected_zip_member")
    prev_date_range = st.session_state.get("selected_date_range")
    raw_bytes = st.session_state.get("raw_file_bytes")
    raw_name = st.session_state.get("raw_file_name")

    if raw_bytes is not None and raw_name and (new_dedup != prev_dedup or chosen_member != prev_member):
        _load_uploaded_bytes(
            raw_bytes,
            raw_name,
            dedup_enabled=new_dedup,
            selected_member=chosen_member,
            open_modal=False,
        )

    st.session_state["dedup_enabled"] = new_dedup
    st.session_state["selected_zip_member"] = chosen_member
    st.session_state["col_map"] = new_map

    df_base = st.session_state.get("df_full", st.session_state.get("df"))
    base_hash = st.session_state.get("dataset_hash", st.session_state.get("dataset_id", "1").split("/")[0])

    # Recompute available date bounds if timestamp column changed
    if df_base is not None and new_map.get("created_at"):
        d_min, d_max = extract_date_range(df_base, new_map["created_at"])
        st.session_state["date_bounds"] = (d_min, d_max)
    else:
        st.session_state["date_bounds"] = (None, None)

    if df_base is not None and new_date_range is not None and new_map.get("created_at"):
        start_d, end_d = new_date_range
        filtered_df = filter_by_date_range(df_base, new_map["created_at"], start_d, end_d)
        if filtered_df.empty:
            st.warning("No rows match the selected date range; keeping previous data.")
        else:
            range_folder = f"{start_d.strftime('%Y%m%d')}_{end_d.strftime('%Y%m%d')}"
            st.session_state["df"] = filtered_df
            st.session_state["meta"]["rows"] = len(filtered_df)
            st.session_state["selected_date_range"] = (start_d, end_d)
            st.session_state["dataset_id"] = f"{base_hash}/{range_folder}"
    elif df_base is not None:
        st.session_state["df"] = df_base
        st.session_state["meta"]["rows"] = len(df_base)
        st.session_state["selected_date_range"] = None
        st.session_state["dataset_id"] = base_hash

    st.session_state["graph_cache_key"] = None
    if new_date_range != prev_date_range:
        for stale_key in ("wc_res", "overview_res", "comm_comp_df", "comm_dist_map", "df_tune", "graph_res", "last_rendered_trial"):
            st.session_state.pop(stale_key, None)
    st.toast("Dataset settings updated.")


def _get_or_build_graph(df: pd.DataFrame, col_map: dict, directed: bool, min_weight: int, remove_loops: bool):
    """Build or retrieve cached NetworkX graph for the current graph settings."""
    cache_key = (
        id(df),
        col_map.get("source"),
        col_map.get("target"),
        col_map.get("source_followers"),
        col_map.get("target_followers"),
        directed,
        min_weight,
        remove_loops,
    )
    if st.session_state.get("graph_cache_key") != cache_key:
        G, edges_df = build_retweet_graph(
            df,
            source_col=col_map["source"],
            target_col=col_map["target"],
            source_followers_col=col_map.get("source_followers"),
            target_followers_col=col_map.get("target_followers"),
            directed=directed,
            min_weight=min_weight,
            remove_self_loops=remove_loops,
        )
        st.session_state["graph_cache_key"] = cache_key
        st.session_state["graph_obj"] = G
        st.session_state["edges_df"] = edges_df
    return st.session_state["graph_obj"], st.session_state["edges_df"]


# ==============================================================================
# SIDEBAR: BRANDING, GOOGLE DRIVE AUTH & CLEAN DATASET UPLOAD
# ==============================================================================
with st.sidebar:
    st.markdown(f"## {APP_ICON} {APP_NAME}")
    st.caption(APP_TAGLINE)

    storage = _get_storage_manager()
    if storage.is_drive_connected:
        user_info = st.session_state.get("gdrive_user") or {}
        st.markdown('<span class="pulsenet-badge-ok">Google Drive Connected</span>', unsafe_allow_html=True)
        st.caption(f"Account: {user_info.get('emailAddress', 'Authorized')}")
        if st.button("Google Drive Settings", use_container_width=True):
            show_google_auth_modal()
    else:
        st.markdown('<span class="pulsenet-badge-local">Local Storage Mode</span>', unsafe_allow_html=True)
        if st.button("Connect Google Drive", type="primary", use_container_width=True):
            show_google_auth_modal()

    st.divider()
    st.subheader("Dataset")

    uploaded = st.file_uploader(
        "Upload dataset (.csv or .zip)",
        type=["csv", "zip"],
        help="After uploading, a configuration modal will open for duplicate removal and column mapping.",
    )
    if uploaded is not None:
        file_bytes = uploaded.getvalue()
        file_hash = _compute_file_hash(file_bytes)
        if st.session_state.get("dataset_hash") != file_hash:
            try:
                _load_uploaded_bytes(
                    file_bytes,
                    uploaded.name,
                    dedup_enabled=True,
                    open_modal=True,
                )
            except Exception as exc:
                st.error(f"Failed to load dataset: {exc}")

    if storage.is_drive_connected:
        if st.button("Load from Google Drive", use_container_width=True, key="btn_open_drive_modal"):
            def _handle_drive_pick(chosen_file: dict) -> None:
                try:
                    raw_bytes = run_with_progress(
                        f"Downloading {chosen_file['name']}",
                        lambda cb: (cb(0.3, "Downloading from Google Drive..."), storage.download_drive_file(chosen_file["id"]))[1],
                    )
                    _load_uploaded_bytes(
                        raw_bytes,
                        chosen_file["name"],
                        dedup_enabled=True,
                        open_modal=True,
                    )
                except Exception as exc:
                    st.error(f"Failed to load from Drive: {exc}")

            show_drive_dataset_modal(storage, _handle_drive_pick)

    if "df" in st.session_state:
        active_meta = st.session_state["meta"]
        active_id = st.session_state.get("dataset_id", "1")
        st.caption(f"Loaded: **`{active_meta['filename']}`**\n\nStorage: `storage/{active_id}/`")
        if st.button("Configure Dataset", use_container_width=True, key="btn_open_dataset_cfg"):
            show_dataset_config_modal(
                meta=active_meta,
                col_map=st.session_state.get("col_map", guess_column_mapping(active_meta["column_names"])),
                dedup_enabled=st.session_state.get("dedup_enabled", True),
                dataset_id=active_id,
                zip_members=st.session_state.get("zip_members"),
                selected_zip_member=st.session_state.get("selected_zip_member"),
                date_bounds=st.session_state.get("date_bounds"),
                current_date_range=st.session_state.get("selected_date_range"),
                on_apply=_apply_dataset_config,
            )

# Auto-open Dataset Configuration modal once right after uploading a new file
if st.session_state.pop("open_dataset_cfg_modal", False) and "df" in st.session_state:
    active_meta = st.session_state["meta"]
    show_dataset_config_modal(
        meta=active_meta,
        col_map=st.session_state.get("col_map", guess_column_mapping(active_meta["column_names"])),
        dedup_enabled=st.session_state.get("dedup_enabled", True),
        dataset_id=st.session_state.get("dataset_id", "1"),
        zip_members=st.session_state.get("zip_members"),
        selected_zip_member=st.session_state.get("selected_zip_member"),
        date_bounds=st.session_state.get("date_bounds"),
        current_date_range=st.session_state.get("selected_date_range"),
        on_apply=_apply_dataset_config,
    )


# ==============================================================================
# MAIN CONTENT AREA
# ==============================================================================
st.title(f"{APP_ICON} {APP_NAME}: {APP_TAGLINE}")

if "df" not in st.session_state:
    st.markdown(
        """
        Upload a **CSV** or **ZIP** social-media interaction dataset in the sidebar to begin,
        or try the built-in sample dataset right away.
        """
    )
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.info("**1. WordCloud**\n\nExtract keywords with YAKE & Indonesian stemming (Sastrawi).")
    col_b.info("**2. Network Overview**\n\nInspect density, clustering, cohesion, and top central actors.")
    col_c.info("**3. Communities**\n\nCompare Leiden, Infomap, & Louvain with hyperparameter tuning.")
    col_d.info("**4. SNA Graph**\n\nRender K-Core ForceAtlas2 + Datashader network visualizations.")

    if st.button("Load Sample Demo Dataset", type="primary"):
        demo_df, demo_meta = _create_demo_dataset()
        demo_map = guess_column_mapping(demo_meta["column_names"])
        st.session_state["df_full"] = demo_df
        st.session_state["df"] = demo_df
        st.session_state["meta"] = demo_meta
        st.session_state["dataset_hash"] = "1"
        st.session_state["dataset_id"] = "1"
        st.session_state["date_bounds"] = extract_date_range(demo_df, demo_map["created_at"]) if demo_map.get("created_at") else (None, None)
        st.session_state["selected_date_range"] = None
        st.session_state["dedup_enabled"] = True
        st.session_state["col_map"] = demo_map
        st.session_state["graph_cache_key"] = None
        st.rerun()
    st.stop()


df = st.session_state["df"]
meta = st.session_state["meta"]
col_map = st.session_state["col_map"]

date_min, date_max = (None, None)
if col_map.get("created_at"):
    date_min, date_max = extract_date_range(df, col_map["created_at"])

date_range_str = (
    f"{date_min.strftime('%Y-%m-%d')} → {date_max.strftime('%Y-%m-%d')}"
    if date_min is not None and date_max is not None
    else "N/A"
)

render_kpi_grid(
    [
        ("Active Rows", f"{meta['rows']:,}"),
        ("Duplicates Removed", f"{meta['duplicates_removed']:,}"),
        ("Date Range", date_range_str),
        ("Columns", f"{meta['columns']}"),
    ],
    columns=4,
)

with st.expander(f"Dataset Preview — {meta['csv_name']}", expanded=False):
    st.dataframe(df.head(50), use_container_width=True)

tab_wc, tab_overview, tab_comm, tab_graph, tab_research = st.tabs(
    [
        "☁️ WordCloud & Keywords",
        "📊 Network Overview",
        "🧩 Network Communities",
        "🕸️ SNA Graph",
        "🔬 Research Lab",
    ]
)


# ==============================================================================
# TAB 1: WORDCLOUD & KEYWORDS
# ==============================================================================
with tab_wc:
    st.subheader("Keyword Extraction & WordCloud")
    if not col_map.get("text"):
        st.warning("Please select a **Text Column** via **Configure Dataset** in the sidebar.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        wc_lang = c1.selectbox("Language", ["id", "en", "ms"], index=0)
        wc_ngram = c2.slider("Max N-gram Size", 1, 3, 2)
        wc_num_kw = c3.slider("Keywords per Tweet", 1, 5, 1)
        wc_dedup_lim = c4.slider("YAKE Dedup Threshold", 0.1, 1.0, 0.8, 0.05)

        c5, c6, c7, c8 = st.columns(4)
        wc_use_yake = c5.checkbox("Use YAKE Extractor", value=True, help="Uncheck for faster raw word frequency.")
        wc_use_stem = c6.checkbox("Sastrawi Stemming", value=True)
        wc_max_words = c7.slider("Max Words in Cloud", 30, 300, 150, 10)
        wc_max_rows = c8.number_input("Max Unique Texts (0 = All)", min_value=0, value=0, step=1000)

        with st.expander("Appearance & Custom Stopwords / Protected Terms", expanded=False):
            a1, a2, a3, a4 = st.columns(4)
            wc_width = a1.number_input("Width (px)", 400, 2400, 1000, 100)
            wc_height = a2.number_input("Height (px)", 300, 1600, 500, 100)
            wc_bg = a3.selectbox("Background Color", ["white", "black", "#0F172A"])
            wc_cmap = a4.selectbox("Colormap", ["viridis", "plasma", "inferno", "coolwarm", "Blues", "YlGnBu"])

            stop_text = st.text_area(
                "Custom Stopwords (comma-separated)",
                value=", ".join(DEFAULT_CUSTOM_STOPWORDS),
                height=90,
            )
            prot_text = st.text_area(
                "Protected Terms (never stemmed, comma-separated)",
                value=", ".join(DEFAULT_PROTECTED_TERMS),
                height=70,
            )

        if st.button("Generate WordCloud", type="primary", key="btn_wc"):
            custom_sw = [w.strip() for w in stop_text.split(",") if w.strip()]
            prot_terms = [w.strip() for w in prot_text.split(",") if w.strip()]
            try:
                wc_res = run_with_progress(
                    "Generating WordCloud",
                    lambda cb: extract_and_generate_wordcloud(
                        df=df,
                        text_column=col_map["text"],
                        language=wc_lang,
                        max_ngram_size=wc_ngram,
                        dedup_lim=wc_dedup_lim,
                        num_keywords=wc_num_kw,
                        use_yake=wc_use_yake,
                        use_stemming=wc_use_stem,
                        custom_stopwords=custom_sw,
                        protected_terms=prot_terms,
                        max_rows=int(wc_max_rows) if wc_max_rows > 0 else None,
                        wc_width=int(wc_width),
                        wc_height=int(wc_height),
                        wc_max_words=int(wc_max_words),
                        wc_background_color=wc_bg,
                        wc_colormap=wc_cmap,
                        progress_callback=cb,
                    ),
                )
                st.session_state["wc_res"] = wc_res
                msg = storage.save_bytes("wordcloud.png", wc_res["image_bytes"], "image/png")
                st.toast(msg)
            except Exception as exc:
                st.error(f"WordCloud generation failed: {exc}")

        if "wc_res" in st.session_state:
            wc_res = st.session_state["wc_res"]
            st.caption(f"Processed **{wc_res['unique_texts']:,}** unique text entries.")
            col_img, col_tbl = st.columns([3, 2])
            with col_img:
                st.image(wc_res["image_bytes"], use_container_width=True)
                st.download_button(
                    "Download WordCloud PNG",
                    data=wc_res["image_bytes"],
                    file_name="wordcloud.png",
                    mime="image/png",
                )
            with col_tbl:
                fig_bar = px.bar(
                    wc_res["top_words_df"].head(15).iloc[::-1],
                    x="Frequency",
                    y="Keyword",
                    orientation="h",
                    title="Top 15 Keywords",
                )
                fig_bar.update_layout(height=420, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig_bar, use_container_width=True)
                st.download_button(
                    "Download Keywords CSV",
                    data=wc_res["top_words_df"].to_csv(index=False).encode("utf-8"),
                    file_name="top_keywords.csv",
                    mime="text/csv",
                )


# ==============================================================================
# TAB 2: NETWORK OVERVIEW & CENTRALITY (INCREMENTAL / RESUMABLE)
# ==============================================================================
with tab_overview:
    st.subheader("Network Overview & Centrality Analysis")
    if not col_map.get("source") or not col_map.get("target"):
        st.warning("Please select **Source** and **Target** columns via **Configure Dataset** in the sidebar.")
    else:
        g1, g2, g3, g4 = st.columns(4)
        net_directed = g1.checkbox("Directed Graph", value=True)
        net_min_weight = g2.number_input("Min Edge Weight", min_value=1, value=1, step=1)
        net_remove_loops = g3.checkbox("Remove Self-Loops", value=False)
        net_top_n = g4.slider("Top N Actors", 5, 50, 10)

        with st.expander("Centrality & Caching Parameters", expanded=False):
            p1, p2, p3, p4 = st.columns(4)
            bet_k = p1.slider("Betweenness Sample (k)", 0, 1000, 500, 50, help="0 skips betweenness for speed.")
            eig_iter = p2.number_input("Eigenvector Max Iter", 500, 20000, 5000, 500)
            calc_close = p3.checkbox("Compute Closeness Centrality", value=False, help="Can be slow on very large graphs.")
            use_cache = p4.checkbox(
                "Resume / Load from Cache",
                value=True,
                help="Loads already-completed steps from storage/<hash>/ (or fallback storage/1/) so interrupted runs don't restart from scratch.",
            )

        run_ov_clicked = st.button("Compute Network Overview", type="primary", use_container_width=True, key="btn_overview")

        # Live placeholders so each result renders immediately as it finishes
        live_progress = st.empty()
        live_summary = st.empty()
        live_actors = st.empty()
        live_subtables = st.empty()
        live_closeness = st.empty()

        def _render_overview_snapshot(ov_snap: dict) -> None:
            if ov_snap.get("summary"):
                with live_summary.container():
                    summary_items = list(ov_snap["summary"].items())
                    render_kpi_grid(summary_items, columns=4)
            if ov_snap.get("top_actors") is not None and not ov_snap["top_actors"].empty:
                with live_actors.container():
                    st.markdown("### Top Actors")
                    st.dataframe(ov_snap["top_actors"], use_container_width=True)
            has_out = ov_snap.get("top_outdegree") is not None and not ov_snap["top_outdegree"].empty
            has_eig = ov_snap.get("top_eigenvector") is not None and not ov_snap["top_eigenvector"].empty
            if has_out or has_eig:
                with live_subtables.container():
                    sub_cols = st.columns(2)
                    if has_out:
                        with sub_cols[0]:
                            st.markdown("#### Top Out-Degree (Most Active Retweeters)")
                            st.dataframe(ov_snap["top_outdegree"], use_container_width=True)
                    if has_eig:
                        with sub_cols[1]:
                            st.markdown("#### Top Eigenvector (Most Influential)")
                            st.dataframe(ov_snap["top_eigenvector"], use_container_width=True)
            if ov_snap.get("top_closeness") is not None and not ov_snap["top_closeness"].empty:
                with live_closeness.container():
                    st.markdown("#### Top Closeness Centrality")
                    st.dataframe(ov_snap["top_closeness"], use_container_width=True)

        def _load_cached_overview() -> dict:
            raw_sum = storage.load_bytes("network_summary.json")
            raw_act = storage.load_bytes("top10_node_metrics.csv")
            raw_out = storage.load_bytes("top_outdegree.csv")
            raw_eig = storage.load_bytes("top_eigenvector.csv")
            raw_cls = storage.load_bytes("top_closeness.csv")
            return {
                "summary": json.loads(raw_sum.decode("utf-8")) if raw_sum else {},
                "top_actors": pd.read_csv(pd.io.common.BytesIO(raw_act)) if raw_act else None,
                "top_outdegree": pd.read_csv(pd.io.common.BytesIO(raw_out)) if raw_out else None,
                "top_eigenvector": pd.read_csv(pd.io.common.BytesIO(raw_eig)) if raw_eig else None,
                "top_closeness": pd.read_csv(pd.io.common.BytesIO(raw_cls)) if raw_cls else None,
            }

        if run_ov_clicked:
            try:
                existing = _load_cached_overview() if use_cache else {}
                G, _edges_df = _get_or_build_graph(df, col_map, net_directed, int(net_min_weight), net_remove_loops)

                pbar = live_progress.progress(0, text="Starting incremental Network Overview...")
                latest_snap = existing or {}

                for step_name, pct, msg, snap in iter_network_overview_steps(
                    G,
                    betweenness_k=int(bet_k),
                    eigenvector_max_iter=int(eig_iter),
                    compute_closeness=calc_close,
                    top_n=int(net_top_n),
                    existing_summary=existing.get("summary"),
                    existing_actors=existing.get("top_actors"),
                    existing_outdegree=existing.get("top_outdegree"),
                    existing_eigenvector=existing.get("top_eigenvector"),
                    existing_closeness=existing.get("top_closeness"),
                ):
                    latest_snap = snap
                    st.session_state["overview_res"] = snap
                    pbar.progress(max(0.0, min(1.0, float(pct))), text=msg)
                    # Render immediately so completed results stay visible step-by-step
                    _render_overview_snapshot(snap)

                    # Persist each completed step immediately so disconnects don't lose work
                    if snap.get("summary") and step_name in ("basic", "clustering", "components", "louvain"):
                        storage.save_bytes(
                            "network_summary.json",
                            json.dumps(snap["summary"], indent=4).encode("utf-8"),
                            "application/json",
                        )
                    if snap.get("top_actors") is not None and step_name in ("degree", "betweenness", "eigenvector"):
                        storage.save_bytes(
                            "top10_node_metrics.csv",
                            snap["top_actors"].to_csv(index=False).encode("utf-8"),
                            "text/csv",
                        )
                    if snap.get("top_outdegree") is not None and step_name == "degree":
                        storage.save_bytes(
                            "top_outdegree.csv",
                            snap["top_outdegree"].to_csv(index=False).encode("utf-8"),
                            "text/csv",
                        )
                    if snap.get("top_eigenvector") is not None and step_name == "eigenvector":
                        storage.save_bytes(
                            "top_eigenvector.csv",
                            snap["top_eigenvector"].to_csv(index=False).encode("utf-8"),
                            "text/csv",
                        )
                    if snap.get("top_closeness") is not None and step_name == "closeness":
                        storage.save_bytes(
                            "top_closeness.csv",
                            snap["top_closeness"].to_csv(index=False).encode("utf-8"),
                            "text/csv",
                        )

                live_progress.empty()
                storage.save_bytes(
                    "retweet_network.gexf",
                    graph_to_gexf_bytes(G),
                    "application/xml",
                )
                st.toast(f"Network Overview saved to storage/{storage.dataset_id}/!")
            except Exception as exc:
                live_progress.empty()
                st.error(f"Network Overview interrupted: {exc}. Completed steps have been saved.")
        elif "overview_res" in st.session_state:
            _render_overview_snapshot(st.session_state["overview_res"])

        if "overview_res" in st.session_state:
            ov = st.session_state["overview_res"]
            if "edges_df" in st.session_state and "graph_obj" in st.session_state:
                d1, d2, d3 = st.columns(3)
                d1.download_button(
                    "Download Edge List (CSV)",
                    data=st.session_state["edges_df"].to_csv(index=False).encode("utf-8"),
                    file_name="retweet_network.csv",
                    mime="text/csv",
                )
                d2.download_button(
                    "Download Summary (JSON)",
                    data=json.dumps(ov["summary"], indent=4).encode("utf-8"),
                    file_name="network_summary.json",
                    mime="application/json",
                )
                d3.download_button(
                    "Download Graph (GEXF for Gephi)",
                    data=graph_to_gexf_bytes(st.session_state["graph_obj"]),
                    file_name="retweet_network.gexf",
                    mime="application/xml",
                )


# ==============================================================================
# TAB 3: NETWORK COMMUNITIES & HYPERPARAMETER TUNING
# ==============================================================================
with tab_comm:
    st.subheader("Community Detection & Hyperparameter Tuning")
    if not col_map.get("source") or not col_map.get("target"):
        st.warning("Please select **Source** and **Target** columns via **Configure Dataset** in the sidebar.")
    else:
        selected_algos = st.multiselect(
            "Algorithms to Compare",
            options=["Leiden", "Infomap", "Louvain", "LPA", "LDA"],
            default=["Leiden", "Infomap", "Louvain"],
        )

        c1, c2, c3, c4 = st.columns(4)
        leiden_obj = c1.selectbox("Leiden Objective", ["modularity", "CPM"])
        leiden_res = c2.number_input("Leiden Resolution", min_value=0.01, max_value=10.0, value=1.00, step=0.05, format="%.2f")
        infomap_trials = c3.number_input("Infomap Trials", min_value=1, max_value=100, value=10, step=1)
        louvain_res = c4.number_input("Louvain Resolution", min_value=0.01, max_value=10.0, value=1.00, step=0.05, format="%.2f")

        lpa_weighted_single, lpa_trials_single = True, 5
        if "LPA" in selected_algos:
            lp1, lp2 = st.columns(2)
            lpa_trials_single = lp1.number_input("LPA Trials (best modularity)", min_value=1, max_value=50, value=5, step=1, key="lpa_trials_single")
            lpa_weighted_single = lp2.checkbox("LPA Use Edge Weights", value=True, key="lpa_weighted_single")

        lda_k_single, lda_a_single, lda_b_single, lda_iter_single = 10, 0.1, 0.1, 15
        if "LDA" in selected_algos:
            l1, l2, l3, l4 = st.columns(4)
            lda_k_single = l1.number_input("LDA Communities (K)", min_value=2, max_value=100, value=10, step=1)
            lda_a_single = l2.number_input("LDA Alpha (doc_topic_prior)", min_value=0.001, max_value=10.0, value=0.10, step=0.05, format="%.3f")
            lda_b_single = l3.number_input("LDA Beta (topic_word_prior)", min_value=0.001, max_value=10.0, value=0.10, step=0.05, format="%.3f")
            lda_iter_single = l4.number_input("LDA Max Iter", min_value=5, max_value=100, value=15, step=5)

        if st.button("Run Community Detection", type="primary", key="btn_comm"):
            try:
                G, _ = _get_or_build_graph(df, col_map, True, 1, False)
                comp_df, dist_map = run_with_progress(
                    "Running community detection",
                    lambda cb: run_community_detection(
                        G,
                        algorithms=selected_algos,
                        leiden_obj=leiden_obj,
                        leiden_resolution=leiden_res,
                        infomap_trials=infomap_trials,
                        louvain_resolution=louvain_res,
                        lpa_weighted=lpa_weighted_single,
                        lpa_trials=int(lpa_trials_single),
                        lda_n_components=int(lda_k_single),
                        lda_alpha=float(lda_a_single),
                        lda_beta=float(lda_b_single),
                        lda_max_iter=int(lda_iter_single),
                        progress_callback=cb,
                    ),
                )
                st.session_state["comm_comp_df"] = comp_df
                st.session_state["comm_dist_map"] = dist_map
                storage.save_bytes(
                    "community_results_v2.json",
                    comp_df.to_json(orient="records", indent=4).encode("utf-8"),
                    "application/json",
                )
                st.toast("Community detection results saved!")
            except Exception as exc:
                st.error(f"Community detection failed: {exc}")

        if "comm_comp_df" in st.session_state:
            st.markdown("### Algorithm Comparison")
            st.dataframe(st.session_state["comm_comp_df"], use_container_width=True)

            dist_map = st.session_state.get("comm_dist_map", {})
            if dist_map:
                chosen_dist = st.selectbox("View Community Size Distribution", list(dist_map.keys()))
                fig_dist = px.bar(
                    dist_map[chosen_dist],
                    x="Community_ID",
                    y="Node_Count",
                    title=f"Top 20 Communities — {chosen_dist}",
                )
                st.plotly_chart(fig_dist, use_container_width=True)

        st.divider()
        with st.expander("Hyperparameter Tuning Grid (K-Core + Resolution + LPA + LDA)", expanded=False):
            st.caption("Enter custom comma-separated numbers. Use `0` in **K-Core Thresholds** for the full (unfiltered) graph.")
            t1, t2 = st.columns(2)
            tune_leiden_obj = t1.multiselect("Leiden Objectives", ["modularity", "CPM"], default=["modularity", "CPM"])
            tune_kcore_raw = t2.text_input(
                "K-Core Thresholds (0 = Full graph)",
                value="0, 2, 5" if meta["rows"] < 2000 else "0, 5, 10",
                help="Comma-separated integers, e.g., 0, 2, 5, 10.",
            )
            t3, t4, t5 = st.columns(3)
            tune_leiden_res_raw = t3.text_input(
                "Leiden Resolutions",
                value="0.25, 0.5, 0.75, 1.0, 1.25, 1.5",
                help="Comma-separated decimals.",
            )
            tune_louv_res_raw = t4.text_input(
                "Louvain Resolutions",
                value="0.25, 0.5, 0.75, 1.0, 1.25, 1.5",
                help="Comma-separated decimals.",
            )
            tune_info_trials_raw = t5.text_input(
                "Infomap Trials",
                value="10, 20",
                help="Comma-separated integers, e.g., 10, 20, 50.",
            )

            include_lpa_tune = st.checkbox(
                "Include LPA (Label Propagation Algorithm) in Tuning Grid",
                value=True,
                help="Fast near-linear time community detection. Runs multiple seeded trials and keeps the highest-modularity partition.",
            )
            tune_lpa_trials_raw, tune_lpa_weighted = "5, 10", True
            if include_lpa_tune:
                lpa1, lpa2 = st.columns(2)
                tune_lpa_trials_raw = lpa1.text_input(
                    "LPA Trials",
                    value="5, 10",
                    help="Comma-separated integers (each trial picks the best modularity across seeded runs).",
                    key="tune_lpa_trials_raw",
                )
                tune_lpa_weighted = lpa2.checkbox(
                    "LPA Use Edge Weights",
                    value=True,
                    help="Weight label voting by retweet edge weight.",
                    key="tune_lpa_weighted",
                )

            include_lda_tune = st.checkbox(
                "Include Link-Based LDA (single baseline run per K-Core)",
                value=False,
                help="LDA groups nodes by similar neighbors (structural equivalence), so it typically produces negative modularity on retweet networks. Runs once per K-Core by default.",
            )
            tune_lda_k_raw, tune_lda_a_raw, tune_lda_b_raw, tune_lda_iter = "4", "0.1", "0.1", 15
            if include_lda_tune:
                st.caption(
                    "Default optimal baseline (`K=4, α=0.1, β=0.1`, single run per K-Core). "
                    "Edit with comma-separated values only if you want to sweep multiple settings."
                )
                ld1, ld2, ld3, ld4 = st.columns(4)
                tune_lda_k_raw = ld1.text_input(
                    "LDA Communities (K)",
                    value="4",
                    help="Single integer for 1 run per K-Core (or comma-separated to sweep).",
                )
                tune_lda_a_raw = ld2.text_input(
                    "LDA Alpha (doc_topic_prior)",
                    value="0.1",
                    help="Default 0.1 gives sharp single-community assignments.",
                )
                tune_lda_b_raw = ld3.text_input(
                    "LDA Beta (topic_word_prior)",
                    value="0.1",
                    help="Default 0.1 keeps distinct neighbor profiles per community.",
                )
                tune_lda_iter = ld4.number_input("LDA Max Iter", min_value=5, max_value=100, value=15, step=5, key="tune_lda_iter")

            run_col, cache_col = st.columns([1.2, 1])
            run_tune_clicked = run_col.button("Run Hyperparameter Tuning", type="primary", use_container_width=True, key="btn_tune")
            load_cache_clicked = cache_col.button("Load Saved Tuning CSV", use_container_width=True, key="btn_load_tune_cache")

            if load_cache_clicked:
                def _apply_loaded_tune(df_loaded: pd.DataFrame, source_name: str) -> None:
                    df_reloaded = compute_pareto_front(
                        df_loaded.drop(columns=["Summary"], errors="ignore"),
                        maximize_cols=["Modularity", "Coverage"],
                        minimize_cols=["Average Conductance"],
                    )
                    st.session_state["df_tune"] = df_reloaded
                    st.toast(f"Loaded {len(df_reloaded)} trials from {source_name}!")

                show_load_tuning_modal(storage, _apply_loaded_tune)

            if run_tune_clicked:
                try:
                    tune_kcore_vals = parse_number_list(tune_kcore_raw, cast=int)
                    tune_leiden_res = parse_number_list(tune_leiden_res_raw, cast=float)
                    tune_louv_res = parse_number_list(tune_louv_res_raw, cast=float)
                    tune_info_trials = parse_number_list(tune_info_trials_raw, cast=int)
                    tune_lpa_trials = parse_number_list(tune_lpa_trials_raw, cast=int) if include_lpa_tune else []
                    tune_lda_k = parse_number_list(tune_lda_k_raw, cast=int) if include_lda_tune else []
                    tune_lda_a = parse_number_list(tune_lda_a_raw, cast=float) if include_lda_tune else []
                    tune_lda_b = parse_number_list(tune_lda_b_raw, cast=float) if include_lda_tune else []

                    G, _ = _get_or_build_graph(df, col_map, True, 1, False)
                    df_tune = run_with_progress(
                        "Running hyperparameter tuning",
                        lambda cb: run_hyperparameter_tuning(
                            G,
                            leiden_objectives=tune_leiden_obj,
                            leiden_resolutions=tune_leiden_res,
                            infomap_trials=tune_info_trials,
                            louvain_resolutions=tune_louv_res,
                            k_core_values=tune_kcore_vals,
                            lpa_trials=tune_lpa_trials,
                            lpa_weighted=tune_lpa_weighted,
                            lda_k_values=tune_lda_k,
                            lda_alphas=tune_lda_a,
                            lda_betas=tune_lda_b,
                            lda_max_iter=int(tune_lda_iter),
                            progress_callback=cb,
                        ),
                    )
                    df_tune = compute_pareto_front(
                        df_tune,
                        maximize_cols=["Modularity", "Coverage"],
                        minimize_cols=["Average Conductance"],
                    )
                    st.session_state["df_tune"] = df_tune
                    storage.save_bytes(
                        "hyperparameter_tuning_results.csv",
                        df_tune.to_csv(index=False).encode("utf-8"),
                        "text/csv",
                    )
                    st.toast("Tuning results saved!")
                except Exception as exc:
                    st.error(f"Hyperparameter tuning failed: {exc}")

            if "df_tune" in st.session_state:
                df_t = st.session_state["df_tune"]

                def _kcore_sort_key(label: str) -> int:
                    import re as _re
                    m = _re.search(r"k=(\d+)", str(label))
                    return int(m.group(1)) if m else 0

                def _render_tuning_subtable(sub_df: pd.DataFrame, key_suffix: str) -> None:
                    sub_clean = sub_df.drop(columns=["Summary"], errors="ignore").reset_index(drop=True)
                    sub_clean = compute_pareto_front(
                        sub_clean,
                        maximize_cols=["Modularity", "Coverage"],
                        minimize_cols=["Average Conductance"],
                    )
                    sub_pareto = int(sub_clean["Summary"].str.startswith("Pareto").sum()) if "Summary" in sub_clean.columns else 0

                    # Responsive 2x2 comparison charts grid above the tuning table
                    if not sub_clean.empty and {"Algoritma", "Modularity"}.issubset(sub_clean.columns):
                        chart_df = sub_clean.copy()
                        chart_df["Config"] = (
                            chart_df["Algoritma"].astype(str)
                            + " ("
                            + chart_df["Parameter"].astype(str)
                            + ")"
                        )
                        chart_df["Pareto_Status"] = chart_df["Summary"].apply(
                            lambda s: "Pareto-Optimal" if str(s).startswith("Pareto") else "Dominated"
                        )
                        if "Jumlah Komunitas" in chart_df.columns:
                            chart_df["Comm_Size"] = pd.to_numeric(chart_df["Jumlah Komunitas"], errors="coerce").fillna(1).clip(lower=1)
                        else:
                            chart_df["Comm_Size"] = 1

                        st.markdown("##### Algorithm Comparison Charts")
                        row1_c1, row1_c2 = st.columns(2)
                        with row1_c1:
                            fig_mod = px.bar(
                                chart_df.sort_values(by="Modularity", ascending=True),
                                x="Modularity",
                                y="Config",
                                color="Algoritma",
                                orientation="h",
                                title="Modularity by Configuration",
                                hover_data=["Jumlah Komunitas", "Summary"],
                            )
                            fig_mod.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10), legend_title_text="")
                            st.plotly_chart(fig_mod, use_container_width=True, key=f"chart_mod_{key_suffix}")

                        with row1_c2:
                            if "Average Conductance" in chart_df.columns:
                                fig_tradeoff = px.scatter(
                                    chart_df,
                                    x="Average Conductance",
                                    y="Modularity",
                                    color="Algoritma",
                                    symbol="Pareto_Status",
                                    size="Comm_Size",
                                    size_max=28,
                                    hover_name="Config",
                                    hover_data=["Coverage", "Jumlah Komunitas", "Summary"],
                                    title="Modularity vs. Avg Conductance (top-left is best)",
                                )
                                fig_tradeoff.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10), legend_title_text="")
                                st.plotly_chart(fig_tradeoff, use_container_width=True, key=f"chart_tradeoff_{key_suffix}")

                        row2_c1, row2_c2 = st.columns(2)
                        with row2_c1:
                            if "Coverage" in chart_df.columns:
                                fig_cov = px.scatter(
                                    chart_df,
                                    x="Coverage",
                                    y="Modularity",
                                    color="Algoritma",
                                    symbol="Pareto_Status",
                                    size="Comm_Size",
                                    size_max=28,
                                    hover_name="Config",
                                    hover_data=["Average Conductance", "Jumlah Komunitas", "Summary"],
                                    title="Modularity vs. Coverage (top-right is best)",
                                )
                                fig_cov.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10), legend_title_text="")
                                st.plotly_chart(fig_cov, use_container_width=True, key=f"chart_cov_{key_suffix}")

                        with row2_c2:
                            has_runtime = (
                                "Runtime (s)" in chart_df.columns
                                and pd.to_numeric(chart_df["Runtime (s)"], errors="coerce").fillna(0).gt(0).any()
                            )
                            if has_runtime:
                                fig_rt = px.scatter(
                                    chart_df,
                                    x="Runtime (s)",
                                    y="Modularity",
                                    color="Algoritma",
                                    symbol="Pareto_Status",
                                    hover_name="Config",
                                    hover_data=["Jumlah Komunitas", "Summary"],
                                    title="Runtime (s) vs. Modularity (top-left is best)",
                                )
                                fig_rt.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10), legend_title_text="")
                                st.plotly_chart(fig_rt, use_container_width=True, key=f"chart_rt_{key_suffix}")
                            else:
                                fig_cnt = px.bar(
                                    chart_df,
                                    x="Config",
                                    y="Comm_Size",
                                    color="Algoritma",
                                    title="Detected Communities by Configuration",
                                    hover_data=["Modularity", "Summary"],
                                )
                                fig_cnt.update_layout(
                                    height=340,
                                    margin=dict(l=10, r=10, t=40, b=10),
                                    xaxis_tickangle=-35,
                                    yaxis_title="Communities",
                                    legend_title_text="",
                                )
                                st.plotly_chart(fig_cnt, use_container_width=True, key=f"chart_cnt_{key_suffix}")

                    st.caption(
                        f"Showing **{len(sub_clean)}** configurations (**{sub_pareto}** Pareto-optimal). "
                        "Click a row inside the table to select it, then click **Render Selected Trial**."
                    )

                    selection_event = st.dataframe(
                        sub_clean,
                        use_container_width=True,
                        on_select="rerun",
                        selection_mode="single-row",
                        key=f"tune_table_select_{key_suffix}",
                    )

                    selected_rows = (
                        selection_event.selection.rows
                        if selection_event and hasattr(selection_event, "selection")
                        else []
                    )
                    selected_idx = selected_rows[0] if selected_rows else None

                    if selected_idx is not None:
                        sel_row = sub_clean.iloc[selected_idx]
                        r_kcore = str(sel_row.get("K-Core", "Full (k=0)"))
                        r_algo = str(sel_row.get("Algoritma", "Louvain"))
                        r_param = str(sel_row.get("Parameter", ""))
                        is_empty = int(sel_row.get("Nodes", 1)) == 0
                        btn_label = f"Render Trial #{selected_idx + 1} ({r_kcore}, {r_algo}, {r_param})"
                        if st.button(
                            btn_label,
                            type="primary",
                            disabled=is_empty,
                            use_container_width=True,
                            key=f"btn_render_selected_{key_suffix}",
                        ):
                            try:
                                parsed = parse_trial_params(r_kcore, r_algo, r_param)
                                rm_loops = parsed["k_core_val"] > 0
                                G, _ = _get_or_build_graph(df, col_map, True, 1, rm_loops)
                                graph_res = run_with_progress(
                                    f"Rendering trial #{selected_idx + 1} ({r_kcore}, {r_algo}, {r_param})",
                                    lambda cb: render_sna_graph(
                                        G,
                                        k_core_val=parsed["k_core_val"],
                                        remove_self_loops=rm_loops,
                                        community_algo=parsed["community_algo"],
                                        resolution=parsed["resolution"],
                                        infomap_trials=parsed["infomap_trials"],
                                        lpa_trials=parsed["lpa_trials"],
                                        lpa_weighted=parsed["lpa_weighted"],
                                        lda_n_components=parsed["lda_n_components"],
                                        lda_alpha=parsed["lda_alpha"],
                                        lda_beta=parsed["lda_beta"],
                                        top_k_communities=10,
                                        iterations=None,
                                        plot_size=1400,
                                        bg_theme="Light (#FFFFFF)",
                                        node_spread_px=2,
                                        show_labels=True,
                                        max_labels=80,
                                        curved_edges=True,
                                        edge_curvature=0.18,
                                        color_edges_by_community=True,
                                        clip_outliers=True,
                                        use_layout_cache=True,
                                        cache_dir=storage.active_local_dir,
                                        progress_callback=cb,
                                    ),
                                )
                                st.session_state["graph_res"] = graph_res
                                st.session_state["last_rendered_trial"] = (
                                    f"Trial #{selected_idx + 1} — {r_kcore} | {r_algo} | {r_param}"
                                )
                                st.session_state["switch_to_graph_tab"] = True
                                storage.save_bytes("sna_graph.png", graph_res["image_bytes"], "image/png")
                                storage.save_bytes(
                                    "sna_kcore.gexf",
                                    graph_to_gexf_bytes(graph_res["kcore_graph"]),
                                    "application/xml",
                                )
                                st.toast(f"Trial #{selected_idx + 1} rendered! Opening SNA Graph tab...")
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Failed to render trial #{selected_idx + 1}: {exc}")
                    else:
                        st.button(
                            "Render Selected Trial",
                            disabled=True,
                            use_container_width=True,
                            key=f"btn_render_disabled_{key_suffix}",
                        )

                if "K-Core" in df_t.columns:
                    unique_kcores = sorted(df_t["K-Core"].dropna().unique().tolist(), key=_kcore_sort_key)
                else:
                    unique_kcores = []

                if len(unique_kcores) > 1:
                    kcore_tabs = st.tabs(unique_kcores)
                    for k_tab, k_label in zip(kcore_tabs, unique_kcores):
                        with k_tab:
                            safe_key = str(k_label).lower().replace(" ", "_").replace("(", "").replace(")", "").replace("=", "")
                            _render_tuning_subtable(df_t[df_t["K-Core"] == k_label], safe_key)
                else:
                    _render_tuning_subtable(df_t, "single")


# ==============================================================================
# TAB 4: SNA GRAPH VISUALIZATION
# ==============================================================================
with tab_graph:
    st.subheader("SNA Graph Visualization (K-Core + ForceAtlas2 + Datashader)")
    if not col_map.get("source") or not col_map.get("target"):
        st.warning("Please select **Source** and **Target** columns via **Configure Dataset** in the sidebar.")
    else:
        if not HAS_FA2:
            st.info("`fa2` / `fa2_modified` is not installed; NetworkX Spring Layout will be used as fallback.")

        v1, v2, v3, v4 = st.columns(4)
        k_core_val = v1.slider("K-Core Threshold (k)", 0, 25, 2 if meta["rows"] < 2000 else 10, help="0 = Full unfiltered graph")
        vis_algo = v2.selectbox("Community Coloring", ["Louvain", "Leiden", "Infomap", "LPA", "LDA"])
        top_k_comm = v3.slider("Highlighted Top Communities", 3, 15, 10)
        vis_bg = v4.selectbox("Canvas Theme", ["Light (#FFFFFF)", "Dark (#000000)"])

        vis_lpa_trials, vis_lpa_weighted = 5, True
        if vis_algo == "LPA":
            vp1, vp2 = st.columns(2)
            vis_lpa_trials = vp1.number_input("LPA Trials (best modularity)", min_value=1, max_value=50, value=5, step=1, key="vis_lpa_trials")
            vis_lpa_weighted = vp2.checkbox("LPA Use Edge Weights", value=True, key="vis_lpa_weighted")

        vis_lda_k, vis_lda_a, vis_lda_b = 10, 0.1, 0.1
        if vis_algo == "LDA":
            vl1, vl2, vl3 = st.columns(3)
            vis_lda_k = vl1.number_input("LDA Communities (K)", min_value=2, max_value=100, value=10, step=1, key="vis_lda_k")
            vis_lda_a = vl2.number_input("LDA Alpha", min_value=0.001, max_value=10.0, value=0.10, step=0.05, format="%.3f", key="vis_lda_a")
            vis_lda_b = vl3.number_input("LDA Beta", min_value=0.001, max_value=10.0, value=0.10, step=0.05, format="%.3f", key="vis_lda_b")

        with st.expander("Layout, Edges & Labels Parameters", expanded=False):
            al1, al2 = st.columns(2)
            auto_layout = al1.checkbox(
                "Auto-tune Iterations, Scaling Ratio & Gravity",
                value=True,
                help="Automatically chooses iterations, spacing, gravity, node sizes, and edge opacity based on graph size.",
            )
            use_layout_cache = al2.checkbox(
                "Use Cached Layout (much faster re-renders)",
                value=True,
                help="Saves computed (x, y) coordinates to ./storage/layouts/ so changing community algorithm, colors, or labels finishes in seconds.",
            )
            l1, l2, l3, l4 = st.columns(4)
            fa2_iter = l1.slider("Layout Iterations", 50, 1000, 300, 50, disabled=auto_layout)
            fa2_scaling = l2.number_input("Scaling Ratio", 1.0, 200.0, 40.0, 1.0, disabled=auto_layout)
            fa2_gravity = l3.number_input("Gravity", 0.01, 5.0, 0.05, 0.01, format="%.2f", disabled=auto_layout)
            plot_res = l4.slider("Image Resolution (px)", 600, 2400, 1400, 100)

            r1, r2, r3, r4 = st.columns(4)
            lin_log = r1.checkbox("LinLog Mode (if supported)", value=False)
            barnes_hut = r2.checkbox("Barnes-Hut Optimization", value=True)
            spread_px = r3.slider("Node Base Size", 0, 5, 2)
            clip_outliers = r4.checkbox(
                "Smart Zoom (Focus Main Network)",
                value=True,
                help="Frames around the Largest Connected Component and trims extreme outliers so isolated specks don't shrink the graph.",
            )

            e1, e2, e3, e4 = st.columns(4)
            show_labels = e1.checkbox("Show Node Labels", value=True, help="Larger labels for higher-degree hubs with overlap avoidance.")
            max_labels = e2.slider("Max Labels Shown", 10, 250, 80, 10)
            curved_edges = e3.checkbox("Curved Edges", value=True)
            edge_curvature = e4.slider("Edge Curvature", 0.0, 0.5, 0.18, 0.02)
            color_edges = st.checkbox("Color Edges by Community", value=True)

        if st.button("Render SNA Graph", type="primary", key="btn_graph"):
            try:
                G, _ = _get_or_build_graph(df, col_map, True, 1, True)
                graph_res = run_with_progress(
                    "Rendering SNA Graph",
                    lambda cb: render_sna_graph(
                        G,
                        k_core_val=int(k_core_val),
                        remove_self_loops=True,
                        community_algo=vis_algo,
                        lpa_trials=int(vis_lpa_trials),
                        lpa_weighted=vis_lpa_weighted,
                        lda_n_components=int(vis_lda_k),
                        lda_alpha=float(vis_lda_a),
                        lda_beta=float(vis_lda_b),
                        top_k_communities=int(top_k_comm),
                        iterations=None if auto_layout else int(fa2_iter),
                        scaling_ratio=None if auto_layout else float(fa2_scaling),
                        gravity=None if auto_layout else float(fa2_gravity),
                        lin_log_mode=lin_log,
                        barnes_hut_optimize=barnes_hut,
                        plot_size=int(plot_res),
                        bg_theme=vis_bg,
                        node_spread_px=int(spread_px),
                        show_labels=show_labels,
                        max_labels=int(max_labels),
                        curved_edges=curved_edges,
                        edge_curvature=float(edge_curvature),
                        color_edges_by_community=color_edges,
                        clip_outliers=clip_outliers,
                        use_layout_cache=use_layout_cache,
                        cache_dir=storage.active_local_dir,
                        progress_callback=cb,
                    ),
                )
                st.session_state["graph_res"] = graph_res
                st.session_state["last_rendered_trial"] = (
                    f"Manual — k={int(k_core_val)} | {vis_algo}"
                )
                storage.save_bytes("sna_graph.png", graph_res["image_bytes"], "image/png")
                storage.save_bytes(
                    "sna_kcore.gexf",
                    graph_to_gexf_bytes(graph_res["kcore_graph"]),
                    "application/xml",
                )
                st.toast("SNA Graph saved to storage!")
            except Exception as exc:
                st.error(f"SNA Graph rendering failed: {exc}")

        if "graph_res" in st.session_state:
            gres = st.session_state["graph_res"]
            if st.session_state.get("last_rendered_trial"):
                st.info(f"**Active Graph:** {st.session_state['last_rendered_trial']}")
            total_comms = gres.get("total_communities", len(gres["legend_df"]))
            st.caption(
                f"Nodes: **{gres['kcore_nodes']:,}** | "
                f"Edges: **{gres['kcore_edges']:,}** | "
                f"Communities: **{total_comms:,}** | "
                f"Layout: **{gres['layout_used']}**"
            )
            export_stem = gres.get("export_stem", "sna_graph")
            col_g, col_leg = st.columns([3, 1])
            with col_g:
                st.image(gres["image_bytes"], use_container_width=True)
                d_png, d_gexf = st.columns(2)
                d_png.download_button(
                    "Download Graph PNG",
                    data=gres["image_bytes"],
                    file_name=f"sna_graph_{export_stem}.png",
                    mime="image/png",
                )
                d_gexf.download_button(
                    "Download K-Core GEXF",
                    data=graph_to_gexf_bytes(gres["kcore_graph"]),
                    file_name=f"sna_kcore_{export_stem}.gexf",
                    mime="application/xml",
                )
            with col_leg:
                st.markdown("#### Community Legend")
                for _, row in gres["legend_df"].iterrows():
                    st.markdown(
                        f"<div style='display:flex;align-items:center;gap:8px;margin-bottom:6px;'>"
                        f"<span style='width:14px;height:14px;border-radius:3px;background:{row['Color']};display:inline-block;'></span>"
                        f"<span><b>{row['Community']}</b> ({row['Nodes']:,} nodes)</span>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                if total_comms > len(gres["legend_df"]) and "Other" not in gres["legend_df"]["Community"].values:
                    st.caption(f"Showing top {len(gres['legend_df'])} of {total_comms} communities.")
                elif "Other" in gres["legend_df"]["Community"].values:
                    st.caption(f"Top {len(gres['legend_df']) - 1} shown; remaining grouped into **Other** (total: {total_comms}).")

                comm_top_nodes = gres.get("community_top_nodes", {})
                if comm_top_nodes:
                    st.write("")
                    run_info = st.session_state.get("last_rendered_trial", export_stem)
                    if st.button(
                        "View Top 10 Nodes per Community",
                        use_container_width=True,
                        key="btn_open_comm_top10_modal",
                    ):
                        show_community_top_nodes_modal(
                            gres["legend_df"],
                            comm_top_nodes,
                            export_stem=export_stem,
                            run_info=run_info,
                        )


# ==============================================================================
# TAB 5: RESEARCH LAB (METHODOLOGICAL BENCHMARKING & REPRODUCIBILITY)
# ==============================================================================
with tab_research:
    st.subheader("Research Lab — Statistical Validation, Cartography & Reproducibility")
    # st.caption(
    #     "Publication-ready tools: degree-preserving null-model validation, multi-seed stability (NMI), "
    #     "Guimerà–Amaral role cartography, Indonesian NLP ablation, and one-click experiment bundle export."
    # )

    if not col_map.get("source") or not col_map.get("target"):
        st.warning("Please select **Source** and **Target** columns via **Configure Dataset** in the sidebar.")
    else:
        # 1. Null-Model Significance Test
        with st.expander("1. Null-Model Significance Test (Degree-Preserving Rewiring)", expanded=True):
            nm1, nm2, nm3 = st.columns(3)
            nm_kcore = nm1.number_input("K-Core Filter (0 = Full)", min_value=0, max_value=50, value=0, step=1, key="nm_kcore")
            nm_random = nm2.number_input("Random Null Graphs", min_value=3, max_value=50, value=5, step=1, key="nm_random")
            nm_obs_mod = nm3.number_input("Observed Modularity (0 = Auto Louvain)", min_value=0.0, max_value=1.0, value=0.0, step=0.01, format="%.4f", key="nm_obs_mod")

            if st.button("Run Null-Model Test", key="btn_null_model"):
                try:
                    import networkx as _nx
                    G_base, _ = _get_or_build_graph(df, col_map, True, 1, True)
                    G_eval = G_base if int(nm_kcore) == 0 else _nx.k_core(G_base, k=int(nm_kcore))
                    if G_eval.number_of_nodes() == 0:
                        raise ValueError(f"No nodes satisfy K-Core k={int(nm_kcore)}.")

                    obs_m = float(nm_obs_mod)
                    if obs_m == 0.0:
                        from community import community_louvain as _cl
                        G_u = G_eval.to_undirected()
                        part_obs = _cl.best_partition(G_u)
                        obs_m = _cl.modularity(part_obs, G_u)

                    nm_res = run_with_progress(
                        "Running null-model validation",
                        lambda cb: evaluate_null_model_baseline(
                            G_eval,
                            observed_modularity=obs_m,
                            n_random=int(nm_random),
                            progress_callback=cb,
                        ),
                    )
                    st.session_state["nm_res"] = nm_res
                except Exception as exc:
                    st.error(f"Null-model validation failed: {exc}")

            if "nm_res" in st.session_state:
                nm = st.session_state["nm_res"]
                render_kpi_grid(
                    [
                        ("Observed Modularity", f"{nm['observed_modularity']:.4f}"),
                        ("Null Mean ± Std", f"{nm['null_mean']:.4f} ± {nm['null_std']:.4f}"),
                        ("Z-Score", f"{nm['z_score']}"),
                        ("Empirical p-value", f"{nm['empirical_p']:.4f}"),
                    ],
                    columns=4,
                )
                if nm["significant_at_0_05"]:
                    st.success("Statistically significant community structure (not explained by degree sequence alone).")
                else:
                    st.info("Observed modularity is within the range expected from degree-preserving random graphs.")

        # 2. Multi-Seed Community Stability
        with st.expander("2. Multi-Seed Community Stability (Mean Pairwise NMI)", expanded=False):
            st1, st2, st3, st4 = st.columns(4)
            stb_algo = st1.selectbox("Algorithm", ["Leiden", "Louvain", "Infomap"], key="stb_algo")
            stb_obj = st2.selectbox("Leiden Objective", ["modularity", "CPM"], key="stb_obj")
            stb_res = st3.number_input("Resolution", min_value=0.01, max_value=10.0, value=1.00, step=0.05, format="%.2f", key="stb_res")
            stb_runs = st4.number_input("Repeated Runs", min_value=2, max_value=20, value=4, step=1, key="stb_runs")

            if st.button("Measure Stability (NMI)", key="btn_stability"):
                try:
                    G_base, _ = _get_or_build_graph(df, col_map, True, 1, False)
                    with st.spinner(f"Running {stb_algo} {int(stb_runs)} times..."):
                        stb_out = compute_multi_seed_stability(
                            G_base,
                            algorithm=stb_algo,
                            leiden_obj=stb_obj,
                            resolution=float(stb_res),
                            n_runs=int(stb_runs),
                        )
                    st.session_state["stb_out"] = stb_out
                except Exception as exc:
                    st.error(f"Stability analysis failed: {exc}")

            if "stb_out" in st.session_state:
                so = st.session_state["stb_out"]
                render_kpi_grid(
                    [
                        ("Algorithm", so["algorithm"]),
                        ("Mean NMI ± Std", f"{so['mean_nmi']:.4f} ± {so['std_nmi']:.4f}"),
                        ("Mean Modularity", f"{so['mean_modularity']:.4f}"),
                        ("Modularity Std", f"{so['std_modularity']:.4f}"),
                    ],
                    columns=4,
                )

        # 3. Guimerà–Amaral Role Cartography
        with st.expander("3. Actor Role Cartography (Guimerà–Amaral z–P)", expanded=False):
            rc_kcore = st.number_input("K-Core Filter (0 = Full)", min_value=0, max_value=50, value=0, step=1, key="rc_kcore")
            if st.button("Compute Role Cartography", key="btn_cartography"):
                try:
                    import networkx as _nx
                    G_base, _ = _get_or_build_graph(df, col_map, True, 1, True)
                    G_eval = G_base if int(rc_kcore) == 0 else _nx.k_core(G_base, k=int(rc_kcore))
                    if G_eval.number_of_nodes() == 0:
                        raise ValueError(f"No nodes satisfy K-Core k={int(rc_kcore)}.")
                    with st.spinner("Computing within-module degree (z_i) and participation coefficient (P_i)..."):
                        roles_df, roles_summary_df = compute_role_cartography(G_eval)
                    st.session_state["roles_df"] = roles_df
                    st.session_state["roles_summary_df"] = roles_summary_df
                except Exception as exc:
                    st.error(f"Role cartography failed: {exc}")

            if "roles_df" in st.session_state:
                rdf = st.session_state["roles_df"]
                rsum = st.session_state["roles_summary_df"]
                col_sc, col_sm = st.columns([3, 2])
                with col_sc:
                    fig_zp = px.scatter(
                        rdf,
                        x="Participation_Coeff",
                        y="Z_Score",
                        color="Role",
                        hover_data=["Account", "Community", "Degree"],
                        title="Guimerà–Amaral Cartography (z_i vs P_i)",
                    )
                    fig_zp.add_hline(y=2.5, line_dash="dash", line_color="gray")
                    st.plotly_chart(fig_zp, use_container_width=True)
                with col_sm:
                    st.markdown("#### Role Distribution")
                    st.dataframe(rsum, use_container_width=True)
                st.dataframe(rdf.head(50), use_container_width=True)

        # 4. Indonesian NLP Ablation Study
        with st.expander("4. Indonesian NLP Preprocessing Ablation", expanded=False):
            if not col_map.get("text"):
                st.warning("Please select a **Text Column** via **Configure Dataset** in the sidebar.")
            else:
                ab_max_rows = st.number_input("Max Unique Texts", min_value=50, max_value=10000, value=500, step=50, key="ab_max_rows")
                if st.button("Run NLP Ablation", key="btn_ablation"):
                    try:
                        with st.spinner("Running 4-stage preprocessing ablation..."):
                            ab_df, ab_top = run_nlp_ablation(
                                df,
                                text_column=col_map["text"],
                                max_rows=int(ab_max_rows),
                            )
                        st.session_state["ab_df"] = ab_df
                        st.session_state["ab_top"] = ab_top
                    except Exception as exc:
                        st.error(f"NLP ablation failed: {exc}")

                if "ab_df" in st.session_state:
                    st.dataframe(st.session_state["ab_df"], use_container_width=True)

        # 5. One-Click Reproducibility Bundle
        st.divider()
        # st.markdown("### 5. One-Click Reproducibility Bundle")
        # st.write("Package dataset SHA-256 hash, environment metadata, all computed tables (CSV + LaTeX), figures (PNG), and a Markdown summary into a single ZIP archive.")

        if st.button("Build Experiment Bundle (ZIP)", type="primary", key="btn_bundle", help="Package dataset SHA-256 hash, environment metadata, all computed tables (CSV + LaTeX), figures (PNG), and a Markdown summary into a single ZIP archive."):
            try:
                ds_hash = compute_dataset_hash(df)
                tables: dict[str, pd.DataFrame] = {}
                latex_tables: dict[str, str] = {}
                figures: dict[str, bytes] = {}

                if "overview_res" in st.session_state:
                    ov = st.session_state["overview_res"]
                    tables["top_actors"] = ov["top_actors"]
                    latex_tables["top_actors"] = dataframe_to_latex(ov["top_actors"], "Top Actors by In-Degree", "tab:top_actors")
                if "comm_comp_df" in st.session_state:
                    tables["community_comparison"] = st.session_state["comm_comp_df"]
                    latex_tables["community_comparison"] = dataframe_to_latex(st.session_state["comm_comp_df"], "Community Detection Comparison", "tab:comm_comp")
                if "df_tune" in st.session_state:
                    tables["hyperparameter_tuning"] = st.session_state["df_tune"]
                    latex_tables["hyperparameter_tuning"] = dataframe_to_latex(st.session_state["df_tune"], "Hyperparameter Tuning Results", "tab:tuning")
                if "roles_summary_df" in st.session_state:
                    tables["role_cartography_summary"] = st.session_state["roles_summary_df"]
                    tables["role_cartography_nodes"] = st.session_state["roles_df"]
                if "ab_df" in st.session_state:
                    tables["nlp_ablation"] = st.session_state["ab_df"]
                    latex_tables["nlp_ablation"] = dataframe_to_latex(st.session_state["ab_df"], "Indonesian NLP Preprocessing Ablation", "tab:ablation")

                if "wc_res" in st.session_state:
                    figures["wordcloud"] = st.session_state["wc_res"]["image_bytes"]
                if "graph_res" in st.session_state:
                    figures["sna_graph"] = st.session_state["graph_res"]["image_bytes"]

                manifest = {
                    "dataset_filename": meta.get("filename"),
                    "dataset_sha256": ds_hash,
                    "rows": meta.get("rows"),
                    "columns": meta.get("columns"),
                    "column_mapping": col_map,
                    "null_model_result": st.session_state.get("nm_res"),
                    "stability_result": st.session_state.get("stb_out"),
                }

                bundle_bytes = build_experiment_bundle(
                    manifest=manifest,
                    tables=tables,
                    figures=figures,
                    latex_tables=latex_tables,
                )
                st.session_state["bundle_bytes"] = bundle_bytes
                st.toast("Experiment bundle ready for download!")
            except Exception as exc:
                st.error(f"Failed to build bundle: {exc}")

        if "bundle_bytes" in st.session_state:
            st.download_button(
                "Download Experiment Bundle (.zip)",
                data=st.session_state["bundle_bytes"],
                file_name="pulsenet_experiment_bundle.zip",
                mime="application/zip",
            )


# Programmatic tab switch after clicking "Render" on a tuning trial
if st.session_state.pop("switch_to_graph_tab", False):
    import streamlit.components.v1 as components

    components.html(
        """
        <script>
        (function() {
            const trySwitch = () => {
                const tabs = window.parent.document.querySelectorAll('button[role="tab"]');
                for (const t of tabs) {
                    if (t.innerText && t.innerText.includes('SNA Graph')) {
                        t.click();
                        return true;
                    }
                }
                return false;
            };
            if (!trySwitch()) {
                setTimeout(trySwitch, 150);
            }
        })();
        </script>
        """,
        height=0,
    )
