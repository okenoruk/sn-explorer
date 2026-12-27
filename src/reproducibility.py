"""Reproducibility utilities: dataset fingerprinting, LaTeX table export, and experiment bundles."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import io
import json
import platform
import sys
from typing import Optional
import zipfile

import pandas as pd


def compute_dataset_hash(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 fingerprint of a DataFrame's schema and content."""
    hasher = hashlib.sha256()
    hasher.update(",".join(map(str, df.columns)).encode("utf-8"))
    # Hash row hashes for memory efficiency on large datasets
    row_hashes = pd.util.hash_pandas_object(df, index=False).to_numpy()
    hasher.update(row_hashes.tobytes())
    return hasher.hexdigest()


def _escape_latex(val: object) -> str:
    s = str(val)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    return s


def dataframe_to_latex(df: pd.DataFrame, caption: str, label: str, max_rows: int = 25) -> str:
    """Convert a DataFrame to a clean booktabs-style LaTeX table."""
    subset = df.head(max_rows)
    n_cols = len(subset.columns)
    col_fmt = "l" + "r" * max(0, n_cols - 1)
    header = " & ".join(_escape_latex(c) for c in subset.columns) + r" \\"

    body_lines = []
    for _, row in subset.iterrows():
        line = " & ".join(_escape_latex(v) for v in row.tolist()) + r" \\"
        body_lines.append(line)

    body = "\n".join(body_lines)
    return (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        f"\\caption{{{_escape_latex(caption)}}}\n"
        f"\\label{{{_escape_latex(label)}}}\n"
        f"\\begin{{tabular}}{{{col_fmt}}}\n"
        "\\toprule\n"
        f"{header}\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )


def get_environment_metadata() -> dict:
    """Collect runtime Python and OS metadata for reproducible reporting."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
    }


def build_experiment_bundle(
    manifest: dict,
    tables: Optional[dict[str, pd.DataFrame]] = None,
    figures: Optional[dict[str, bytes]] = None,
    latex_tables: Optional[dict[str, str]] = None,
) -> bytes:
    """Create an in-memory ZIP archive containing all artifacts for publication reproducibility."""
    buf = io.BytesIO()
    full_manifest = {
        "environment": get_environment_metadata(),
        **manifest,
    }

    report_lines = [
        "# PulseNet Reproducible Experiment Report",
        "",
        f"- **Generated (UTC):** {full_manifest['environment']['timestamp_utc']}",
        f"- **Python:** {full_manifest['environment']['python_version']}",
        f"- **Dataset:** {manifest.get('dataset_filename', 'N/A')}",
        f"- **Dataset SHA-256:** `{manifest.get('dataset_sha256', 'N/A')}`",
        "",
    ]

    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("experiment_manifest.json", json.dumps(full_manifest, indent=2, default=str))

        if tables:
            report_lines.append("## Included Tables")
            for name, df in tables.items():
                if df is not None and not df.empty:
                    zf.writestr(f"tables/{name}.csv", df.to_csv(index=False))
                    report_lines.append(f"### {name}")
                    report_lines.append(df.head(15).to_markdown(index=False))
                    report_lines.append("")

        if latex_tables:
            for name, tex in latex_tables.items():
                zf.writestr(f"latex/{name}.tex", tex)

        if figures:
            for name, img_bytes in figures.items():
                if img_bytes:
                    zf.writestr(f"figures/{name}.png", img_bytes)

        zf.writestr("report.md", "\n".join(report_lines))

    buf.seek(0)
    return buf.getvalue()
