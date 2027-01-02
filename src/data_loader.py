"""Dataset loading, ZIP extraction, deduplication, and metadata utilities."""

from __future__ import annotations

import io
import zipfile
from typing import Callable, Optional

import pandas as pd


def list_csv_in_zip(file_bytes: bytes) -> list[str]:
    """Return all CSV file paths inside a ZIP archive."""
    with zipfile.ZipFile(io.BytesIO(file_bytes), "r") as zf:
        return [
            name for name in zf.namelist()
            if name.lower().endswith(".csv") and not name.startswith("__MACOSX")
        ]


def load_dataset(
    file_bytes: bytes,
    filename: str,
    selected_csv_in_zip: Optional[str] = None,
    deduplicate: bool = True,
    dedup_columns: Optional[list[str]] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> tuple[pd.DataFrame, dict]:
    """Load a CSV or ZIP-compressed CSV into a DataFrame with optional deduplication.

    Args:
        file_bytes: Raw bytes of the uploaded CSV or ZIP file.
        filename: Original file name (used to detect `.zip` vs `.csv`).
        selected_csv_in_zip: Specific CSV member inside a ZIP archive to read.
        deduplicate: Whether to drop duplicate rows.
        dedup_columns: Columns used as deduplication key (defaults to ['id_str', 'screen_name'] if present).
        progress_callback: Optional `(progress_0_to_1, status_message)` callback.

    Returns:
        Tuple of `(dataframe, metadata_dict)`.
    """
    if progress_callback:
        progress_callback(0.1, "Reading uploaded file...")

    lower_name = filename.lower()
    source_csv_name = filename

    if lower_name.endswith(".zip"):
        if progress_callback:
            progress_callback(0.25, "Extracting CSV from ZIP archive...")
        with zipfile.ZipFile(io.BytesIO(file_bytes), "r") as zf:
            csv_files = [
                n for n in zf.namelist()
                if n.lower().endswith(".csv") and not n.startswith("__MACOSX")
            ]
            if not csv_files:
                raise FileNotFoundError("No CSV file found inside the uploaded ZIP archive.")
            target_csv = selected_csv_in_zip if selected_csv_in_zip in csv_files else csv_files[0]
            source_csv_name = target_csv
            with zf.open(target_csv) as csv_stream:
                df = pd.read_csv(csv_stream, low_memory=False)
    else:
        df = pd.read_csv(io.BytesIO(file_bytes), low_memory=False)

    original_rows = len(df)
    original_cols = len(df.columns)

    if progress_callback:
        progress_callback(0.7, f"Loaded {original_rows:,} rows. Checking duplicates...")

    if deduplicate:
        cols = dedup_columns or ["id_str", "screen_name"]
        valid_cols = [c for c in cols if c in df.columns]
        if valid_cols:
            df = df.drop_duplicates(subset=valid_cols).reset_index(drop=True)
        else:
            df = df.drop_duplicates().reset_index(drop=True)

    dedup_rows = len(df)

    if progress_callback:
        progress_callback(1.0, "Dataset ready.")

    meta = {
        "filename": filename,
        "csv_name": source_csv_name,
        "original_rows": original_rows,
        "rows": dedup_rows,
        "duplicates_removed": original_rows - dedup_rows,
        "columns": original_cols,
        "column_names": list(df.columns),
    }
    return df, meta


def parse_timestamp_series(series: pd.Series) -> pd.Series:
    """Parse timestamps supporting Twitter's format as well as ISO/generic date strings."""
    parsed = pd.to_datetime(series, format="%a %b %d %H:%M:%S %z %Y", errors="coerce")
    if parsed.isna().all():
        parsed = pd.to_datetime(series, errors="coerce")
    return parsed


def extract_date_range(
    df: pd.DataFrame,
    date_column: str = "created_at_x",
) -> tuple[Optional[pd.Timestamp], Optional[pd.Timestamp]]:
    """Compute min and max timestamps for a date column, handling Twitter date format."""
    if date_column not in df.columns or df.empty:
        return None, None

    series = df[date_column].dropna()
    if series.empty:
        return None, None

    parsed = parse_timestamp_series(series).dropna()
    if parsed.empty:
        return None, None

    return parsed.min(), parsed.max()


def filter_by_date_range(
    df: pd.DataFrame,
    date_column: str,
    start_date,
    end_date,
) -> pd.DataFrame:
    """Filter a DataFrame inclusively to rows whose timestamp falls within `[start_date, end_date]`."""
    if not date_column or date_column not in df.columns or df.empty:
        return df.copy()

    parsed = parse_timestamp_series(df[date_column])
    # Convert to naive UTC/local dates for consistent comparison with Python `date` objects
    row_dates = parsed.dt.date
    mask = (row_dates >= start_date) & (row_dates <= end_date)
    return df.loc[mask.fillna(False)].reset_index(drop=True)


def guess_column_mapping(columns: list[str]) -> dict[str, Optional[str]]:
    """Auto-detect standard dataset columns with sensible fallbacks."""
    col_set = set(columns)

    def pick(candidates: list[str]) -> Optional[str]:
        for c in candidates:
            if c in col_set:
                return c
        return None

    return {
        "text": pick(["full_text", "text", "tweet_text", "content"]),
        "created_at": pick(["created_at_x", "created_at", "timestamp", "date"]),
        "source": pick(["screen_name", "source", "retweeter", "user_screen_name"]),
        "target": pick(["username", "target", "author", "in_reply_to_screen_name"]),
        "tweet_id": pick(["id_str", "id", "tweet_id"]),
        "source_followers": pick(["followers_count", "source_followers"]),
        "target_followers": pick(["followers", "target_followers"]),
    }
