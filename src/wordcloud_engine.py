"""Keyword extraction (YAKE), Indonesian NLP preprocessing (Sastrawi), and WordCloud generation."""

from __future__ import annotations

from collections import Counter
import io
from typing import Callable, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from wordcloud import WordCloud
import yake

from src.config import (
    DEFAULT_CUSTOM_STOPWORDS,
    DEFAULT_NORMALIZATION_MAP,
    DEFAULT_PROTECTED_TERMS,
    STEMMING_ARTIFACTS,
)


def build_stopword_set(custom_stopwords: Optional[list[str]] = None) -> set[str]:
    """Combine Sastrawi default Indonesian stopwords with custom stopwords."""
    factory_sw = StopWordRemoverFactory()
    default_sw = set(factory_sw.get_stop_words())
    extra = set(w.strip().lower() for w in (custom_stopwords if custom_stopwords is not None else DEFAULT_CUSTOM_STOPWORDS) if w.strip())
    return default_sw.union(extra)


def preprocess_keywords_series(
    keywords_series: pd.Series,
    use_stemming: bool = True,
    custom_stopwords: Optional[list[str]] = None,
    protected_terms: Optional[list[str]] = None,
    normalization_map: Optional[dict[str, str]] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> pd.Series:
    """Clean, normalize, stopword-filter, and optionally stem extracted keywords."""
    all_stopwords = build_stopword_set(custom_stopwords)
    protected = set(t.strip().lower() for t in (protected_terms if protected_terms is not None else DEFAULT_PROTECTED_TERMS) if t.strip())
    norm_map = normalization_map if normalization_map is not None else DEFAULT_NORMALIZATION_MAP
    stemmer = StemmerFactory().create_stemmer() if use_stemming else None

    total = len(keywords_series)
    results: list[str] = []
    step = max(1, total // 25)

    for idx, keywords_str in enumerate(keywords_series):
        if progress_callback and idx % step == 0:
            pct = 0.5 + 0.4 * (idx / max(1, total))
            progress_callback(pct, f"Preprocessing & stemming keywords ({idx:,}/{total:,})...")

        if not isinstance(keywords_str, str) or not keywords_str.strip():
            results.append("")
            continue

        processed_keywords: list[str] = []
        for kw in keywords_str.split(","):
            kw = kw.strip().lower()
            if not kw:
                continue

            kw = norm_map.get(kw, kw)
            if kw in protected:
                processed_keywords.append(kw)
                continue

            cleaned_tokens: list[str] = []
            for token in kw.split():
                token = token.strip()
                if not token or token in all_stopwords:
                    continue

                if stemmer is not None:
                    stemmed = stemmer.stem(token).strip()
                    if not stemmed or stemmed in all_stopwords or stemmed in STEMMING_ARTIFACTS:
                        continue
                    cleaned_tokens.append(stemmed)
                else:
                    cleaned_tokens.append(token)

            cleaned_kw = " ".join(cleaned_tokens)
            if cleaned_kw:
                processed_keywords.append(cleaned_kw)

        results.append(", ".join(processed_keywords))

    return pd.Series(results, index=keywords_series.index)


def extract_and_generate_wordcloud(
    df: pd.DataFrame,
    text_column: str = "full_text",
    language: str = "id",
    max_ngram_size: int = 2,
    dedup_lim: float = 0.8,
    num_keywords: int = 1,
    use_yake: bool = True,
    use_stemming: bool = True,
    custom_stopwords: Optional[list[str]] = None,
    protected_terms: Optional[list[str]] = None,
    max_rows: Optional[int] = None,
    wc_width: int = 1000,
    wc_height: int = 500,
    wc_max_words: int = 150,
    wc_background_color: str = "white",
    wc_colormap: str = "viridis",
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> dict:
    """Run YAKE keyword extraction, Sastrawi preprocessing, and generate a WordCloud image.

    Returns:
        Dictionary containing:
        - `image_bytes`: PNG bytes of the rendered WordCloud
        - `top_words_df`: DataFrame of top words and counts
        - `keywords_df`: DataFrame with `text` and `Keywords` columns
        - `unique_texts`: count of deduplicated texts processed
    """
    if text_column not in df.columns:
        raise KeyError(f"Column '{text_column}' not found in dataset.")

    if progress_callback:
        progress_callback(0.05, "Deduplicating text entries...")

    df_text = df[[text_column]].dropna().drop_duplicates(subset=[text_column]).reset_index(drop=True)
    if max_rows and max_rows > 0 and len(df_text) > max_rows:
        df_text = df_text.head(max_rows).copy()

    total = len(df_text)
    if total == 0:
        raise ValueError("No non-empty text rows available to generate a WordCloud.")

    if use_yake:
        kw_extractor = yake.KeywordExtractor(
            lan=language,
            n=max_ngram_size,
            dedupLim=dedup_lim,
            top=num_keywords,
        )
        extracted: list[str] = []
        step = max(1, total // 25)
        for idx, text in enumerate(df_text[text_column]):
            if progress_callback and idx % step == 0:
                pct = 0.08 + 0.42 * (idx / max(1, total))
                progress_callback(pct, f"Extracting keywords with YAKE ({idx:,}/{total:,})...")
            kws = kw_extractor.extract_keywords(str(text))
            extracted.append(", ".join(kw for kw, _score in kws))
        raw_series = pd.Series(extracted, index=df_text.index)
    else:
        if progress_callback:
            progress_callback(0.35, "Preparing raw text tokens...")
        raw_series = df_text[text_column].astype(str)

    df_text["Keywords"] = preprocess_keywords_series(
        raw_series,
        use_stemming=use_stemming,
        custom_stopwords=custom_stopwords,
        protected_terms=protected_terms,
        progress_callback=progress_callback,
    )

    if progress_callback:
        progress_callback(0.92, "Rendering WordCloud image...")

    all_words: list[str] = []
    for row in df_text["Keywords"].dropna():
        all_words.extend(row.replace(",", " ").split())

    counter = Counter(all_words)
    if not counter:
        raise ValueError("All words were filtered out by stopwords/stemming. Try relaxing stopwords.")

    top_words_df = pd.DataFrame(counter.most_common(50), columns=["Keyword", "Frequency"])

    wc = WordCloud(
        width=wc_width,
        height=wc_height,
        max_words=wc_max_words,
        background_color=wc_background_color,
        colormap=wc_colormap,
    ).generate_from_frequencies(counter)

    fig, ax = plt.subplots(figsize=(wc_width / 100, wc_height / 100), dpi=100)
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    plt.tight_layout(pad=0)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    buf.seek(0)

    if progress_callback:
        progress_callback(1.0, "WordCloud complete!")

    return {
        "image_bytes": buf.getvalue(),
        "top_words_df": top_words_df,
        "keywords_df": df_text.rename(columns={text_column: "text"}),
        "unique_texts": total,
    }
