# Release history:

## v1.3.0

### Changes

BREAK: Remove deprecated awesome_cossim_topn
BUG: Fix crash in sp_matmul_topn and zip_sp_matmul_topn when top_n is 0
BUG: Fix 32 bit index overflow in zip_sp_matmul_topn
BUG: [C++] Preserve CSR row boundaries after exact cancellation
BUG: [C++] Do not write to the heap when top_n is 0 by @codemaster844 in https://github.com/ing-bank/sparse_dot_topn/pull/176
ENH: [C++] Stop sizing each sparse product row at top_n distinct columns
CHG: Preserve fractional thresholds for integer sparse products

DEP: Drop support for CPython 3.9
DEP: Require numpy >= 1.21.3 and scipy >= 1.7.3, the oldest versions with CPython 3.10 wheels
PKG: Drop the MacOS x86_64 wheels and the wheels without bundled OpenMP
CICD: Consolidate GitHub workflows, drop CPython 3.9 and MacOS Intel wheels by @twalen in https://github.com/ing-bank/sparse_dot_topn/pull/169
CICD: Bump pypa/cibuildwheel from 4.3.5 to 4.4.0 by @dependabot[bot] in https://github.com/ing-bank/sparse_dot_topn/pull/173

## v1.2.1

### Changes

FIX: Fix import failure when `psutil.cpu_count` cannot determine the number of cores
FIX: `zip_sp_matmul_topn` raises `ValueError` for an empty `C_mats` and accepts matrices with different index dtypes
FIX: `sp_matmul_topn` respects `idx_dtype` when it falls back to `sp_matmul`, now also for `top_n > B.shape[1]`
FIX: [C++] Keep non-positive values when no `threshold` is given; previously float results <= 0 were dropped
FIX: Compute `A * B` for CSC inputs `A`, `B` when `A.shape[0] == B.shape[1]`; previously `A.T * B.T` was returned
CHG: Cast the lower-precision operand when mixing 32 and 64 bit dtypes of the same kind instead of raising `TypeError`

### Internal

FIX: [C++] Use the array form of `std::unique_ptr` for the `zip_sp_matmul_topn` output buffers
CICD: Consolidate the workflows into `ci.yml` and `wheels.yml`, add lint, sanitizer and minimum-dependency jobs
CICD: Build the vendored libomp for MacOS from the latest LLVM release

## v1.2.0

### Changes

DEP: Drop support for CPython 3.8
CICD: Add wheels for CPython 3.14

## v1.1.5

### Changes

BLD: Set rpath for libomp on MacOS to fix compatibility with latest XGBoost version

## v1.1.4

### Changes

PKG: Suppress error for double initialisation of OpenMP

## v1.1.3

### Changes

BLD: Unrestrict nanobind by @RUrlus in #112

### Internal

FIX: [C++] Remove usage of nb::raw_doc

## v1.1.2

### Changes

BLD: Restrict nanobind version to <2.0 by @RUrlus in #111

### Internal

CICD: Add trusted publishing and updated MacOS runners by @RUrlus in #108
MAINT: Correct name typo in readme by @mmtevelde in #110
CICD: Bump pypa/cibuildwheel from 2.18.0 to 2.18.1 by @dependabot in #109

## v1.1.1

### Internal

- FIX: Prevent Scipy from dropping columns that are all zero for sub-matrices

## v1.1.0

Add new function to select top-n from blocks of a sparse matrix matmul.
Function will return a zipped matrix Z, where Z = [sorted top n results > lower_bound for each row of C_j], where C_j = A.dot(B_j) and where B has been split row-wise into sub-matrices B_j.

### API

- ENH: new function zip_sp_matmul_topn can zip matrices zip_j A.dot(B_j)

## v1.0.0

This introduces major and potentially breaking changes to the API.
Please see the migration guide in the README for details.

### API

- API: `awesome_cossim_topn` is superseded with `sp_matmul_topn`.
- API: `awesome_cossim_topn` has been deprecated and will be removed in a future version.
- API: `ntop` parameter has been renamed to `topn`
- API: `lower_bound` parameter has been renamed to `threshold`
- API: `use_threads` and `n_jobs` parameters have been combined into `n_threads`
- API: `return_best_ntop` parameter has been removed
- API: `test_nnz_max` parameter has been removed
- API: default parameter value for `threshold` changed from `0.0` to `None` (disabled)
- API: default parameter value for `sort` changed to `False`

- ENH: Add support for 32 and 64bit integers
- BLD: Add support for CPython 3.12

### Internal

- BLD: Switch to pyproject.toml based setup (scikit-build-core)
- FIX: [C++] Resolve unneeded memory allocation that solved hidden buffer-overrun in multithreaded implementation
- BLD: [C++] Switch to Nanobind bindings
- CHG: [C++] Switch to OpenMP for multithreading
- ENH: [C++] Use MaxHeap to collect top-n results over vector of candidates

## v0.3.6
- Adds support for Cython >= 3.0

## v0.3.5
- Restrict Cython version to <3.0

## v0.3.4
- Add Python 3.11 wheels
- Fix a compilation error when std:: is missing

## v0.3.3
- Upgrade to 0.3.3, since PyPI had versioning problem when we release 0.3.2

## v0.3.2
- Fix the Numpy ABI compatibility issues [issue-48](https://github.com/ing-bank/sparse_dot_topn/issues/48) and all related issues
- Add Github Actions to build Python release in Linux, MacOS and Windows automatically

## v0.3.1
- Adding the possibility to use smaller data type float32 instead of the default float64
- Adding unit tests to cover both data types
- Adding unit tests to cover return_best_ntop==False

## v0.3.0
- defragmented memory used during computation [PR-53](https://github.com/ing-bank/sparse_dot_topn/pull/53)
- Enable Github Action for unit test
- add license metadata [PR-47](https://github.com/ing-bank/sparse_dot_topn/pull/47)

## v0.2.9
- added unit tests. 
- awesome_cossim_topn checks for zero input matrices.
- fix flake8 warnings.

## v0.2.8
- quick fix for nt installation problem [ISSUE-26]

## v0.2.7
- add n_jobs value validation
- matrix dimension validation
- change windows mingw32 compiler
- fix numpy and Cython install dependency

## v0.2.6
- import parallel implementation

## v0.2.5
- fix python 2 install problem

## v0.2.5
- fix python 2 install problem, but failed

## v0.2.3
- Make long description use markdown format

## v0.2.2
- update readme file name

## v0.2.1
- fix the problem when pip install by tar.gz;
- update meta-information of package

## v0.2, Nov 14, 2018:
- improve the function import layer. Now awesome_cossim_topn can be used directly after `from sparse_dot_topn import awesome_cossim_topn`.
- improve the module installation

## v0.1, July 13, 2017:
- Release the first version

