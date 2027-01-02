"""Reusable Streamlit UI helpers: styling, Google Auth modal, KPI cards, and progress wrappers."""

from __future__ import annotations

import json
from typing import Callable, Optional

import streamlit as st

from src.config import DEFAULT_DRIVE_FOLDER_NAME
from src.drive_storage import (
    HAS_GOOGLE_LIBS,
    StorageManager,
    authenticate_with_client_config,
    build_client_config_from_keys,
    load_local_client_secrets,
)


def inject_custom_css() -> None:
    """Apply clean, friendly custom styling for cards, headers, and badges."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        .pulsenet-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1rem 1.25rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
            margin-bottom: 0.75rem;
        }
        .pulsenet-kpi-label {
            font-size: 0.80rem;
            color: #64748B;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .pulsenet-kpi-value {
            font-size: 1.45rem;
            color: #0F172A;
            font-weight: 700;
            margin-top: 0.15rem;
        }
        .pulsenet-badge-ok {
            display: inline-block;
            background: #DCFCE7;
            color: #166534;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .pulsenet-badge-local {
            display: inline-block;
            background: #F1F5F9;
            color: #475569;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_grid(items: list[tuple[str, str]], columns: int = 4) -> None:
    """Render a clean grid of metric cards."""
    for start in range(0, len(items), columns):
        cols = st.columns(columns)
        for idx, (label, val) in enumerate(items[start : start + columns]):
            with cols[idx]:
                st.markdown(
                    f"""
                    <div class="pulsenet-card">
                        <div class="pulsenet-kpi-label">{label}</div>
                        <div class="pulsenet-kpi-value">{val}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def run_with_progress(task_title: str, fn: Callable[[Callable[[float, str], None]], object]):
    """Execute a long-running function with a Streamlit progress bar and status label."""
    progress_bar = st.progress(0, text=f"{task_title}...")

    def _callback(pct: float, message: str) -> None:
        clamped = max(0.0, min(1.0, float(pct)))
        progress_bar.progress(clamped, text=message)

    try:
        result = fn(_callback)
        progress_bar.empty()
        return result
    except Exception:
        progress_bar.empty()
        raise


@st.dialog("Google Drive Authorization")
def show_google_auth_modal() -> None:
    """Modal dialog for connecting or disconnecting Google Drive OAuth2 storage."""
    st.write(
        "Connect your Google Drive account to load datasets directly from Drive and "
        "automatically save/cache your SNA graphs, GEXF exports, and community results."
    )

    if not HAS_GOOGLE_LIBS:
        st.error(
            "Google Drive libraries are missing. Install `google-auth`, "
            "`google-auth-oauthlib`, and `google-api-python-client`."
        )
        return

    creds = st.session_state.get("gdrive_creds")
    folder_name = st.text_input(
        "Google Drive Folder Name",
        value=st.session_state.get("gdrive_folder", DEFAULT_DRIVE_FOLDER_NAME),
        help="PulseNet will create and use this folder inside your My Drive.",
    )
    st.session_state["gdrive_folder"] = folder_name

    if creds is not None and getattr(creds, "valid", False):
        manager = StorageManager(creds=creds, drive_folder_name=folder_name)
        user_info = manager.get_user_info() or {}
        st.success(
            f"Connected as **{user_info.get('displayName', 'Google User')}** "
            f"(`{user_info.get('emailAddress', 'unknown')}`)"
        )
        if st.button("Disconnect Google Drive", type="secondary", use_container_width=True):
            st.session_state["gdrive_creds"] = None
            st.session_state["gdrive_user"] = None
            st.rerun()
        return

    st.info(
        "To authorize, provide an OAuth 2.0 **Desktop App** `client_secrets.json` "
        "from Google Cloud Console, or enter your Client ID and Client Secret below."
    )

    auth_method = st.radio(
        "Credentials Source",
        options=["Upload client_secrets.json", "Enter Client ID & Secret", "Use local client_secrets.json"],
        horizontal=True,
    )

    client_config = None
    if auth_method == "Upload client_secrets.json":
        uploaded_secret = st.file_uploader("Upload OAuth JSON", type=["json"], key="gdrive_secret_upload")
        if uploaded_secret is not None:
            client_config = json.loads(uploaded_secret.getvalue().decode("utf-8"))
    elif auth_method == "Enter Client ID & Secret":
        c_id = st.text_input("Google OAuth Client ID", placeholder="123456-abc.apps.googleusercontent.com")
        c_secret = st.text_input("Google OAuth Client Secret", type="password")
        if c_id.strip() and c_secret.strip():
            client_config = build_client_config_from_keys(c_id, c_secret)
    else:
        client_config = load_local_client_secrets()
        if client_config:
            st.success("Found local `client_secrets.json` / `credentials.json`.")
        else:
            st.warning("No `client_secrets.json` or `credentials.json` found in the project root.")

    col1, col2 = st.columns(2)
    with col1:
        if st.button(
            "Authorize with Google",
            type="primary",
            disabled=client_config is None,
            use_container_width=True,
        ):
            try:
                with st.spinner("Opening Google Sign-In in your browser..."):
                    new_creds = authenticate_with_client_config(client_config)
                st.session_state["gdrive_creds"] = new_creds
                manager = StorageManager(creds=new_creds, drive_folder_name=folder_name)
                st.session_state["gdrive_user"] = manager.get_user_info()
                st.success("Google Drive connected!")
                st.rerun()
            except Exception as exc:
                st.error(f"Authorization failed: {exc}")
    with col2:
        if st.button("Continue with Local Storage", use_container_width=True):
            st.rerun()


@st.dialog("Load Saved Tuning Results")
def show_load_tuning_modal(storage: StorageManager, on_load: Callable) -> None:
    """Modal dialog to auto-load saved tuning CSV or upload a new CSV file."""
    import io
    import pandas as pd

    required_cols = {"Algoritma", "Parameter", "Modularity"}
    source_label = "Google Drive / Local Cache" if storage.is_drive_connected else "Local Storage"

    st.markdown(f"#### 1. Saved File ({source_label})")
    saved_df = None
    try:
        cached_bytes = storage.load_bytes("hyperparameter_tuning_results.csv")
        if cached_bytes:
            candidate = pd.read_csv(io.BytesIO(cached_bytes))
            if required_cols.issubset(candidate.columns):
                saved_df = candidate
                kcore_info = (
                    ", ".join(map(str, sorted(saved_df["K-Core"].dropna().unique().tolist())))
                    if "K-Core" in saved_df.columns
                    else "N/A"
                )
                st.success(
                    f"Found **`hyperparameter_tuning_results.csv`** "
                    f"(**{len(saved_df)}** trials · K-Core: `{kcore_info}`)"
                )
                st.dataframe(saved_df.head(5), use_container_width=True)
                if st.button("Use Saved CSV", type="primary", use_container_width=True, key="modal_use_saved_tune"):
                    on_load(saved_df, "saved storage")
                    st.rerun()
            else:
                st.warning("Saved CSV is missing required columns (`Algoritma`, `Parameter`, `Modularity`).")
        else:
            st.info("No saved `hyperparameter_tuning_results.csv` found in storage yet.")
    except Exception as exc:
        st.error(f"Could not read saved CSV: {exc}")

    st.divider()
    st.markdown("#### 2. Or Upload a Different Tuning CSV")
    uploaded_csv = st.file_uploader(
        "Upload tuning results (.csv)",
        type=["csv"],
        key="modal_upload_tune_csv",
        help="Must contain columns: Algoritma, Parameter, Modularity.",
    )
    if uploaded_csv is not None:
        try:
            up_df = pd.read_csv(uploaded_csv)
            missing = required_cols - set(up_df.columns)
            if missing:
                st.error(f"Missing required columns: {', '.join(sorted(missing))}")
            else:
                st.caption(f"Ready to load **{len(up_df)}** trials from `{uploaded_csv.name}`.")
                if st.button("Use Uploaded CSV", type="primary", use_container_width=True, key="modal_use_uploaded_tune"):
                    on_load(up_df, uploaded_csv.name)
                    st.rerun()
        except Exception as exc:
            st.error(f"Failed to parse uploaded CSV: {exc}")

    if st.button("Cancel", use_container_width=True, key="modal_cancel_tune"):
        st.rerun()


@st.dialog("Top 10 Nodes per Community", width="large")
def show_community_top_nodes_modal(
    legend_df,
    community_top_nodes: dict,
    export_stem: str = "community",
    run_info: str = "",
) -> None:
    """Modal dialog displaying Top 10 nodes per community with metrics and labeled CSV export."""
    import pandas as pd

    if run_info:
        st.info(f"**Configuration:** {run_info}")

    st.caption(
        "**Followers**: jumlah pengikut akun (popularitas umum) · "
        "**In-Degree**: total interaksi/retweet yang *diterima* (seberapa besar menjadi pusat perhatian) · "
        "**Out-Degree**: total interaksi/retweet yang *dilakukan* (keaktifan menyebarkan konten) · "
        "**Eigenvector**: pengaruh akun berdasarkan keterhubungannya dengan akun berpengaruh lain."
    )

    combined_frames = []
    available_comms = []
    for _, row in legend_df.iterrows():
        c_name = row["Community"]
        top_df = community_top_nodes.get(c_name)
        if top_df is not None and not top_df.empty:
            available_comms.append((c_name, row["Color"], int(row["Nodes"]), top_df))
            frame = top_df.copy()
            frame.insert(0, "Community", c_name)
            combined_frames.append(frame)

    if not available_comms:
        st.info("No community node data available.")
        return

    combined_df = pd.concat(combined_frames, ignore_index=True)
    all_filename = f"top10_all_{export_stem}.csv"

    st.download_button(
        f"Download All Top 10 Nodes ({all_filename})",
        data=combined_df.to_csv(index=False).encode("utf-8"),
        file_name=all_filename,
        mime="text/csv",
        type="primary",
        use_container_width=True,
        key="modal_dl_all_top10",
    )

    tabs = st.tabs([f"{c_name} ({c_nodes:,})" for c_name, _, c_nodes, _ in available_comms])
    for tab, (c_name, c_color, c_nodes, top_df) in zip(tabs, available_comms):
        with tab:
            st.markdown(
                f"<div style='display:flex;align-items:center;gap:8px;margin-bottom:8px;'>"
                f"<span style='width:12px;height:12px;border-radius:3px;background:{c_color};display:inline-block;'></span>"
                f"<span><b>{c_name}</b> — {c_nodes:,} nodes</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
            st.dataframe(top_df, use_container_width=True, hide_index=True)
            safe_comm = str(c_name).lower().replace(" ", "_")
            comm_filename = f"top10_{safe_comm}_{export_stem}.csv"
            st.download_button(
                f"Download {c_name} Top 10 ({comm_filename})",
                data=top_df.to_csv(index=False).encode("utf-8"),
                file_name=comm_filename,
                mime="text/csv",
                key=f"modal_dl_{safe_comm}",
            )


@st.dialog("Configure Dataset", width="large")
def show_dataset_config_modal(
    meta: dict,
    col_map: dict,
    dedup_enabled: bool,
    dataset_id: str,
    zip_members: Optional[list[str]] = None,
    selected_zip_member: Optional[str] = None,
    date_bounds: Optional[tuple] = None,
    current_date_range: Optional[tuple] = None,
    on_apply: Optional[Callable] = None,
) -> None:
    """Modal dialog for configuring deduplication, ZIP CSV member, date range, and column mapping."""
    st.caption(
        f"File: **`{meta.get('filename', 'dataset')}`** · "
        f"Active rows: **`{meta.get('rows', 0):,}`** · "
        f"Storage folder: **`storage/{dataset_id}/`** (fallback: `storage/1/`)"
    )

    chosen_member = selected_zip_member
    if zip_members and len(zip_members) > 1:
        default_idx = zip_members.index(selected_zip_member) if selected_zip_member in zip_members else 0
        chosen_member = st.selectbox(
            "Select CSV inside ZIP",
            options=zip_members,
            index=default_idx,
            key="modal_zip_member",
        )

    new_dedup = st.checkbox(
        "Remove duplicate rows",
        value=bool(dedup_enabled),
        help="Deduplicates by tweet ID + retweeter when available.",
        key="modal_dedup_checkbox",
    )

    st.divider()
    st.markdown("#### Date Range Filter *(optional)*")
    new_date_range = None
    if date_bounds and date_bounds[0] is not None and date_bounds[1] is not None:
        min_d = date_bounds[0].date() if hasattr(date_bounds[0], "date") else date_bounds[0]
        max_d = date_bounds[1].date() if hasattr(date_bounds[1], "date") else date_bounds[1]
        use_date_filter = st.checkbox(
            "Filter dataset by date range (saves into a date-range subfolder)",
            value=current_date_range is not None,
            help="When enabled, outputs are saved under `storage/<hash>/<YYYYMMDD_YYYYMMDD>/`.",
            key="modal_use_date_filter",
        )
        if use_date_filter:
            default_val = current_date_range if current_date_range is not None else (min_d, max_d)
            picked = st.date_input(
                "Select Date Range",
                value=default_val,
                min_value=min_d,
                max_value=max_d,
                key="modal_date_range_input",
            )
            if isinstance(picked, (tuple, list)) and len(picked) == 2:
                new_date_range = (picked[0], picked[1])
                st.caption(
                    f"Output folder: `storage/<hash>/{picked[0].strftime('%Y%m%d')}_{picked[1].strftime('%Y%m%d')}/`"
                )
            elif picked:
                new_date_range = (picked, picked)
    else:
        st.caption("No valid timestamp column detected yet. Select a **Timestamp Column** below and apply to enable date filtering.")

    st.divider()
    st.markdown("#### Column Mapping")

    cols = meta.get("column_names", [])
    none_opt = ["(None)"] + cols

    def _idx(col_name: Optional[str]) -> int:
        return none_opt.index(col_name) if col_name in cols else 0

    c1, c2 = st.columns(2)
    m_text = c1.selectbox("Text Column (WordCloud)", none_opt, index=_idx(col_map.get("text")), key="modal_map_text")
    m_created = c2.selectbox("Timestamp Column", none_opt, index=_idx(col_map.get("created_at")), key="modal_map_created")

    c3, c4 = st.columns(2)
    m_source = c3.selectbox("Source / Retweeter", none_opt, index=_idx(col_map.get("source")), key="modal_map_source")
    m_target = c4.selectbox("Target / Author", none_opt, index=_idx(col_map.get("target")), key="modal_map_target")

    c5, c6 = st.columns(2)
    m_sfol = c5.selectbox("Source Followers", none_opt, index=_idx(col_map.get("source_followers")), key="modal_map_sfol")
    m_tfol = c6.selectbox("Target Followers", none_opt, index=_idx(col_map.get("target_followers")), key="modal_map_tfol")

    new_map = {
        "text": None if m_text == "(None)" else m_text,
        "created_at": None if m_created == "(None)" else m_created,
        "source": None if m_source == "(None)" else m_source,
        "target": None if m_target == "(None)" else m_target,
        "source_followers": None if m_sfol == "(None)" else m_sfol,
        "target_followers": None if m_tfol == "(None)" else m_tfol,
        "tweet_id": col_map.get("tweet_id"),
    }

    b1, b2 = st.columns(2)
    if b1.button("Apply Settings", type="primary", use_container_width=True, key="modal_apply_dataset_cfg"):
        if on_apply:
            on_apply(new_dedup, new_map, chosen_member, new_date_range)
        st.rerun()
    if b2.button("Close", use_container_width=True, key="modal_close_dataset_cfg"):
        st.rerun()


@st.dialog("Load Dataset from Google Drive")
def show_drive_dataset_modal(storage: StorageManager, on_select: Callable) -> None:
    """Modal dialog for picking a CSV/ZIP dataset from Google Drive."""
    drive_files = storage.list_drive_datasets()
    if not drive_files:
        st.info("No CSV or ZIP files found in your Google Drive.")
        if st.button("Close", use_container_width=True, key="modal_close_drive_empty"):
            st.rerun()
        return

    file_labels = {f"{f['name']}": f for f in drive_files}
    chosen_name = st.selectbox("Select file from Google Drive", list(file_labels.keys()), key="modal_drive_file_pick")
    b1, b2 = st.columns(2)
    if b1.button("Load Selected File", type="primary", use_container_width=True, key="modal_load_drive_file"):
        on_select(file_labels[chosen_name])
        st.rerun()
    if b2.button("Cancel", use_container_width=True, key="modal_cancel_drive_file"):
        st.rerun()
