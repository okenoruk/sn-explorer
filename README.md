# 🕸️ PulseNet — Social Network & Topic Explorer

PulseNet is a modular **Streamlit** web application converted from a Social Network Analysis (SNA) & Topic/Keyword Colab notebook. It lets you upload any Twitter/X retweet or interaction dataset (`.csv` or `.zip`) — or load directly from **Google Drive** — and interactively explore:

1. **WordCloud & Keywords**: YAKE keyword extraction + Indonesian NLP preprocessing (Sastrawi stemming, custom stopwords, protected terms, and normalization) with customizable WordCloud rendering.
2. **Network Overview & Centrality**: Global network metrics (nodes, edges, average degree, density, clustering coefficient, connected components, LCC, Louvain modularity/coverage/conductance, cohesion index) and top-actor rankings (In-Degree, Out-Degree, Betweenness, Eigenvector, Closeness) + Gephi `.gexf` and `.csv` exports.
3. **Network Communities & Tuning**: Side-by-side comparison of **Leiden**, **Infomap**, and **Louvain** with community size distributions and a configurable hyperparameter tuning grid.
4. **SNA Graph Visualization**: K-Core filtering, ForceAtlas2 layout, and high-resolution **Datashader** rendering colored by top communities.

## Project Structure

```
sna-topic/
├── app.py                      # Main Streamlit UI & tab orchestration
├── requirements.txt            # Python dependencies
├── .streamlit/config.toml        # Friendly light theme & 1GB upload limit
├── src/
│   ├── config.py               # App constants & default NLP dictionaries
│   ├── data_loader.py          # CSV/ZIP loading, deduplication, column mapping
│   ├── wordcloud_engine.py     # YAKE + Sastrawi + WordCloud generation
│   ├── network_engine.py       # Graph construction, metrics, centrality, GEXF export
│   ├── community_engine.py     # Leiden, Infomap, Louvain & hyperparameter tuning
│   ├── graph_visualizer.py     # K-Core + ForceAtlas2 + Datashader renderer
│   ├── drive_storage.py        # Google Drive OAuth2 & local cache StorageManager
│   └── ui_components.py        # Google Auth modal, KPI cards, progress wrapper
└── tests/
    └── test_core.py            # Automated unit tests
```

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Optional: Google Drive Storage Setup

PulseNet works out-of-the-box in **Local Storage Mode** (`./storage/`). To enable **Google Drive** storage and dataset loading:

1. Open [Google Cloud Console](https://console.cloud.google.com/) and enable the **Google Drive API**.
2. Create an **OAuth 2.0 Client ID** (Application type: **Desktop app**) and download `client_secrets.json`.
3. In PulseNet, click **Connect Google Drive** in the sidebar to open the authorization modal, upload `client_secrets.json` (or paste your Client ID & Secret), and sign in with Google.
