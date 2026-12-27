# Copyright (c) 2023 ING Analytics Wholesale Banking
"""Build compact, deterministic offline TF-IDF benchmark fixtures from SEC EDGAR company names.

Build-time dependencies (not required to run the offline benchmark):
    pip install pandas scikit-learn

Input dataset:
    SEC EDGAR company names CSV (`sec__edgar_company_info.csv` or `.csv.gz`),
    available from https://www.kaggle.com/datasets/dattapiy/sec-edgar-companies-list

Format:
    Each `.npz` archive stores a `uint8` term-frequency CSR matrix (`data`, `indices`,
    `indptr`, `shape`) plus a 1D `float32` `idf` vector. At benchmark load time,
    `bench/run_benchmark.py` reconstructs the L2-normalized TF-IDF CSR matrix in pure
    NumPy/SciPy (~20-50 ms, identical to scikit-learn TfidfTransformer to within 1 ULP).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

DEFAULT_SEED = 42
FIXED_ZIP_TIMESTAMP = (2024, 1, 1, 0, 0, 0)

FIXTURE_SPECS = [
    {"name": "edgar_word_100k", "n_rows": 100_000, "vectorizer_kwargs": {"min_df": 1}},
    {
        "name": "edgar_char3_40k",
        "n_rows": 40_000,
        "vectorizer_kwargs": {"analyzer": "char_wb", "ngram_range": (3, 3), "min_df": 2},
    },
]


def save_deterministic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write a compressed `.npz` archive with fixed ZIP metadata for byte-for-byte reproducibility."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for key, arr in arrays.items():
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.ascontiguousarray(arr), allow_pickle=False)
            info = zipfile.ZipInfo(filename=f"{key}.npy", date_time=FIXED_ZIP_TIMESTAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, buf.getvalue())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_fixture(names: pd.Series, out_path: Path, n_rows: int, vectorizer_kwargs: dict) -> dict[str, object]:
    subset = names.iloc[:n_rows]
    vectorizer = CountVectorizer(**vectorizer_kwargs)
    tf = vectorizer.fit_transform(subset).tocsr()
    tf.sort_indices()

    max_tf = int(tf.data.max()) if tf.nnz else 0
    if max_tf > 255:
        msg = f"Expected term frequencies <= 255 for uint8 storage, got max={max_tf}"
        raise ValueError(msg)

    tf_u8 = csr_matrix(
        (tf.data.astype(np.uint8), tf.indices.astype(np.int32), tf.indptr.astype(np.int32)), shape=tf.shape
    )

    transformer = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=False)
    transformer.fit(tf)
    idf = transformer.idf_.astype(np.float32)

    # Sanity-check pure NumPy/SciPy reconstruction against scikit-learn on the first 256 rows
    sample_tf = tf_u8[:256].astype(np.float32)
    sample_tf.data *= idf[sample_tf.indices]
    row_norms = np.sqrt(sample_tf.power(2).sum(axis=1)).A1
    sample_tf.data /= np.repeat(np.maximum(row_norms, 1e-12), np.diff(sample_tf.indptr))
    ref = transformer.transform(tf[:256]).astype(np.float32)
    max_diff = float(np.abs(sample_tf - ref).max())
    if max_diff > 1e-6:
        msg = f"Reconstruction mismatch vs scikit-learn: max_diff={max_diff:.3e}"
        raise RuntimeError(msg)

    save_deterministic_npz(
        out_path,
        {
            "data": tf_u8.data,
            "indices": tf_u8.indices,
            "indptr": tf_u8.indptr,
            "shape": np.array(tf_u8.shape, dtype=np.int32),
            "idf": idf,
        },
    )

    digest = sha256_file(out_path)
    return {
        "path": out_path,
        "shape": tf_u8.shape,
        "nnz": int(tf_u8.nnz),
        "nnz_per_row": tf_u8.nnz / tf_u8.shape[0],
        "max_tf": max_tf,
        "size_mb": out_path.stat().st_size / 1e6,
        "max_diff": max_diff,
        "sha256": digest,
    }


def main() -> None:
    bench_dir = Path(__file__).parent.resolve()
    parser = argparse.ArgumentParser(description="Build offline TF-IDF benchmark fixtures from SEC EDGAR CSV.")
    parser.add_argument(
        "--input",
        type=Path,
        default=bench_dir / "sec__edgar_company_info.csv",
        help="Path to sec__edgar_company_info.csv (or .csv.gz).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=bench_dir / "data", help="Output directory for generated .npz fixtures."
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed for deterministic row shuffle.")
    args = parser.parse_args()

    if not args.input.exists():
        msg = f"Input file not found: {args.input}"
        raise FileNotFoundError(msg)

    df = pd.read_csv(args.input)
    names = df["Company Name"].dropna().astype(str).str.lower()
    rng = np.random.default_rng(args.seed)
    names = names.iloc[rng.permutation(len(names))].reset_index(drop=True)

    print(f"Loaded {len(names):,} company names from {args.input.name} (seed={args.seed})")
    for spec in FIXTURE_SPECS:
        out_path = args.output_dir / f"{spec['name']}.npz"
        info = build_fixture(
            names=names, out_path=out_path, n_rows=spec["n_rows"], vectorizer_kwargs=spec["vectorizer_kwargs"]
        )
        print(
            f"- {out_path.name}: shape={info['shape']}, nnz={info['nnz']:,} "
            f"({info['nnz_per_row']:.2f}/row), size={info['size_mb']:.2f} MB, "
            f"max_diff={info['max_diff']:.2e}\n  sha256={info['sha256']}"
        )


if __name__ == "__main__":
    main()
