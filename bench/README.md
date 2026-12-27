# Benchmark sparse-dot-topn

## Offline Real-World TF-IDF Benchmark

`bench/run_benchmark.py` runs deterministic, **offline** benchmarks on real-world SEC EDGAR company-name TF-IDF matrices with **zero network access** and **no extra dependencies** beyond `sparse_dot_topn`'s runtime requirements (`numpy`, `scipy`, `psutil`).

Two compact fixtures are committed under `bench/data/` (~2.3 MB total), stored as `uint8` term-frequency CSR matrices plus 1D `float32` IDF vectors and reconstructed into L2-normalized TF-IDF CSR matrices at load time:

- `bench/data/edgar_word_100k.npz`: 100,000 × 55,169 word TF-IDF (~3.45 nnz/row, split 50k × 50k) — tests Zipfian word skew and hot columns.
- `bench/data/edgar_char3_40k.npz`: 40,000 × 10,168 `char_wb` 3-gram TF-IDF (~20.1 nnz/row, split 20k × 20k) — denser workload stressing accumulators, heaps, and OpenMP scaling.

Both fixtures have pinned SHA-256 checksums verified by `bench/run_benchmark.py` before running.

### Running Baseline vs. Branch Comparisons

```shell
# 1. Baseline on master
git checkout master
pip install --no-build-isolation --no-deps .
python bench/run_benchmark.py --json /tmp/bench_master.json

# 2. Candidate on your branch (using identical compiler/build flags)
git checkout <your-branch>
pip install --no-build-isolation --no-deps .
python bench/run_benchmark.py --json /tmp/bench_branch.json --compare /tmp/bench_master.json
```

Useful flags:
- `--threads 1,4` — specify thread counts (defaults to `1` and `min(4, physical_cores)` when OpenMP is enabled).
- `--dataset word|char3|all` — select fixture set.
- `--repeats 5 --warmup 1` (or `--quick` for `--warmup 1 --repeats 3`).
- `--compare-only baseline.json branch.json` — render a comparison table from two saved runs.
- `--build-info "<flags>"` — record compiler/CMake flags in the Markdown environment header.

### Rebuilding Fixtures (Maintainers Only)

If you need to regenerate `bench/data/*.npz` from `sec__edgar_company_info.csv`:

```shell
pip install pandas scikit-learn
python bench/build_fixtures.py --input bench/sec__edgar_company_info.csv
```
