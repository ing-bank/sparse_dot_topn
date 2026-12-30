# Benchmark sparse-dot-topn

## Offline Real-World TF-IDF Benchmark

`bench/run_benchmark.py` is an **offline A/B benchmark**. It compares two installed builds of `sparse_dot_topn` (normally `master` and a branch), each in its own Python environment, on deterministic real-world SEC EDGAR company-name TF-IDF data, with **zero network access** and **no extra dependencies** beyond `sparse_dot_topn`'s runtime requirements (`numpy`, `scipy`, `psutil`).

### Data

Two compact fixtures are committed under `bench/data/` (~2.3 MB total). They are stored as `uint8` term-frequency CSR matrices plus 1D `float32` IDF vectors and reconstructed into L2-normalized TF-IDF CSR matrices at load time:

- `edgar_word_100k.npz`: 100,000 × 55,169 word TF-IDF (~3.45 nnz/row). 10k query rows are matched against the other 50k rows. Tests Zipfian word skew and hot columns.
- `edgar_char3_40k.npz`: 40,000 × 10,168 `char_wb` 3-gram TF-IDF (~20.1 nnz/row). 4k query rows are matched against the other 20k rows. A denser workload stressing accumulators, heaps, and OpenMP scaling.
- `wide` (generated): 4,000,000 documents resampled from the word fixture's empirical document-length and document-frequency distributions using the raw PCG64 bit stream. It is queried with 100 word-fixture rows, so the kernels write to accumulators with millions of columns that do not fit in cache. Generation takes about 2 s and is deterministic across NumPy versions.

The fixtures' SHA-256 and the wide corpus structure's SHA-256 are pinned and verified before every run.

### Cases

| Dataset | Cases | Threads |
| :--- | :--- | :---: |
| word, char3 | `sp_matmul_topn` top_n=20 with threshold 0.0 / 0.5+density+sort, top_n=100 | 1, N |
| word | `sp_matmul_topn` float64 | 1, N |
| char3 | `sp_matmul_topn` with int64 indices | 1, N |
| word, char3 | `sp_matmul` (10k × 25k and 5k × 10k outputs) | 1, N |
| char3 | `zip_sp_matmul_topn` (4 chunks) | 1 |
| wide | `sp_matmul_topn` top_n=10 (100 rows), `sp_matmul` (32 rows) | 1, N |

Sizes are chosen so that a single-threaded call takes roughly 0.1–0.3 s. A full valid run takes about 4–5 minutes.

### How It Works

- **Inputs:** each build prepares the inputs once (in parallel) and saves them to a temporary directory. Every worker loads them from there, so worker start-up stays short.
- **Interleaved rounds:** each round starts one fresh worker process per build, in ABBA order (A B, B A, A B, ...). Each worker runs every case `warmup + repeats` times. Drift such as thermal throttling or background load affects both builds equally, and process-level effects like memory layout are sampled once per round.
- **One set of case definitions:** workers are started with the orchestrator's copy of the script, so both builds run identical code apart from the library itself.
- **Statistics:** Δ is the ratio of median times over all rounds and repeats. The 95% CI comes from a paired hierarchical bootstrap (rounds, then repeats). **A/A** compares the baseline's odd rounds against its even rounds and estimates the noise floor. Verdicts at threshold T (default 3%):
  - `IMPROVED`: the CI is entirely below 0 and Δ < −T.
  - `REGRESSED`: the CI is entirely above 0 and Δ > T.
  - `NEUTRAL`: the CI lies within ±T.
  - `INCONCLUSIVE`: anything else.
- **Memory:** each case runs in a fresh process per build (several processes run concurrently, since each measures only its own peak), on inputs loaded from disk so allocator caches hold no freed temporaries. The script records the peak growth during a single cold call: Linux `VmHWM` after `clear_refs`, macOS interval-max `phys_footprint`, or RSS sampling elsewhere. Memory workers run with `MallocLargeCache=0` (macOS) and a fixed `MALLOC_MMAP_THRESHOLD_` (glibc), so freed large blocks are returned to the OS and the peak reflects live allocations rather than allocator caching. Without this, whether a freed buffer is reused depends on exact block sizes and can shift the peak by tens of MB. It reports the maximum over 3 processes, because reuse of already-resident free memory can only hide growth. Allocator region jitter of a few MB hits single processes, whereas a real change shifts all of them, so a memory verdict requires the min-max ranges of the two builds to be separated by more than max(T%, 4 MB).
- **Correctness:** SHA-256 of each output's `data`, `indices` and `indptr`, compared across rounds (determinism) and across builds (bit-exact parity).
- **Provenance:** the report records the following and refuses to run if both builds load the same binary or use different Python/NumPy/SciPy versions:
  - the SHA-256 of each loaded extension module and any stray extension modules beside it;
  - the source directory and git revision each build was installed from, with any uncommitted changes;
  - the benchmark script's git blob hash;
  - load averages.

### Running Baseline vs. Branch Comparisons

Build each revision from a clean worktree into its own virtual environment with its own build directory. The default `build/{wheel_tag}` cache is shared between checkouts, and stray untracked extension modules in `src/` get packaged. Pin identical NumPy/SciPy versions in both environments:

```shell
git worktree add /tmp/sdtn-master master
git worktree add /tmp/sdtn-branch <your-branch>
NUMPY=2.2.6 SCIPY=1.15.3  # any versions, but identical for both builds
for name in master branch; do
  python3 -m venv /tmp/venv-$name
  /tmp/venv-$name/bin/pip install "scikit-build-core>=0.4.3" "nanobind>=1.3.2" "numpy==$NUMPY" "scipy==$SCIPY" psutil
  CMAKE_ARGS="-DSDTN_ENABLE_OPENMP=ON" /tmp/venv-$name/bin/pip install --no-build-isolation --no-deps \
      -C build-dir=/tmp/sdtn-build-$name /tmp/sdtn-$name
done

/tmp/venv-master/bin/python /tmp/sdtn-master/bench/run_benchmark.py \
    --baseline /tmp/venv-master/bin/python --candidate /tmp/venv-branch/bin/python \
    --threads 1,4 --json bench_ab.json
```

The orchestrating interpreter only needs `numpy` and `psutil`. The exit code is `1` on any regression or output difference, and `2` if the builds fail the provenance checks.

Useful flags:
- `--threads 1,4`: thread counts (default `1` and `min(4, physical_cores)`).
- `--rounds 6 --repeats 5 --warmup 1`: defaults; fewer than 6 rounds is not valid for PRs.
- `--quick`, `--filter REGEX`, `--dataset word,char3,wide`, `--no-rss`: for development only. The report marks such runs **NOT VALID**.
- `--python PY`: single-build mode with timings and memory but no verdicts.
- `--report bench_ab.json`: re-render a saved report. Verdicts are recomputed from the raw samples.
- `--build-info "<flags>"`: record compiler and CMake flags in the report.

### Rebuilding Fixtures (Maintainers Only)

If you need to regenerate `bench/data/*.npz` from `sec__edgar_company_info.csv`:

```shell
pip install pandas scikit-learn
python bench/build_fixtures.py --input bench/sec__edgar_company_info.csv
```
