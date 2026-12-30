# Introduction to Big Data in the Biomedical Sciences (CPBS 7602)

Public course materials for **CPBS 7602: Introduction to Big Data in the Biomedical Sciences**, part of the Computational Bioscience PhD Program (CPBS) at the University of Colorado Anschutz Medical Campus.

The repository contains the executable course notes, lecture slides and hands-on exercises used in the course. Everything is written as Jupyter notebooks (Python and R), which are also the source for the HTML slides, portable HTML notes and PDFs.

Course taught by [Milton Pividori](https://pivlab.org/). Several lectures and hands-on exercises were co-authored with **Lauren Vanderlinden** (Department of Biomedical Informatics, University of Colorado Anschutz Medical Campus).

Part of the material is based on other courses, in particular:
* [Applied Machine Learning (Cornell CS5785)](https://github.com/kuleshov/cornell-cs5785-2024-applied-ml)

## Course outline

Lectures (`slides/`):

| # | Topic |
|---|-------|
| 01 | Introduction to Machine Learning |
| 02 | Supervised Learning: Classification |
| 03 | Unsupervised Learning: Clustering |
| 04 | Statistical Testing |
| 05 | Supervised Learning: Linear Models for Regression and Classification |
| 06 | Evaluation and Regularization of Supervised Learning Models |
| 07 | Dimensionality Reduction |
| 08 | Ensembling |
| 09 | Multiple Testing and Permutations |
| 10 | Deep Learning |

Most lectures come with a hands-on notebook (`*-hands_on-*.ipynb`), in Python and, for several lectures, also in R.

Journal club sessions:

| # | Paper discussed |
|---|-----------------|
| 01 | Cluster analysis of diabetes patients |
| 02 | Effects of nonlinear signal in gene expression |
| 03 | The specious art of single-cell genomics |

## Setup

1. Install [Miniforge](https://github.com/conda-forge/miniforge).
1. Install [`pipx`](https://github.com/pypa/pipx).
1. Install `conda-lock` using `pipx`:
   ```bash
   pipx install conda-lock
   ```
1. Create and activate the environment:
   ```bash
   conda-lock install --name cu-cpbs-7602 conda-lock.yml
   conda activate cu-cpbs-7602
   ```
1. If you plan to export slides to PDF, install [decktape](https://github.com/astefanutti/decktape):
   ```bash
   npm install -g decktape
   ```

If you prefer to create the environment directly from `environment.yml` (without the pinned lock file):

```bash
conda env create --name cu-cpbs-7602 --file environment.yml
conda activate cu-cpbs-7602
```

If you intend to contribute changes, also install the git hooks:

```bash
pre-commit install
```

### Optional dependencies

A few packages are deliberately kept out of the conda environment, because they are
either unavailable on conda-forge or better installed through their own channel. Install
them only if you need the material that uses them.

**PyTorch** — needed to run or build lecture 10 (deep learning). Install it with `pip`,
following the [official instructions](https://pytorch.org/get-started/locally/), into the
activated `cu-cpbs-7602` environment:

```bash
conda activate cu-cpbs-7602
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

**R package `pwr`** — needed by the lecture 04 R hands-on notebook, for the power
analysis exercise. From an R session in the environment:

```r
install.packages("pwr")
```

**`aspell`** — needed only by the optional `make spellchecks` target. It is a system
package, not a conda one:

```bash
sudo apt install aspell aspell-en    # Debian/Ubuntu
brew install aspell                  # macOS
```

## Running the notebooks

Start JupyterLab with:

```bash
bash utils/run_nbs_server.sh
```

## Building the materials

The build system lives in `slides/`; see [`slides/README.md`](slides/README.md) for details. From that folder:

| Command | Output |
|---------|--------|
| `make notes` | Portable `*.html` course notes with embedded images |
| `make slides` | Reveal.js presentations, `*.slides.html` |
| `make pdfs` | `*.pdf` versions of the notebooks (via `nbconvert`) |
| `make slides-decktape` | Higher-quality PDF slides via decktape |
| `make all` | Notes, slides and PDFs |
| `make clean` | Remove all generated files |

Individual targets also work, e.g. `make lecture10-deep-learning.slides.html`.

## Course data

The hands-on notebooks download their datasets at runtime from **Dropbox share links embedded directly in the notebooks**. A few small datasets are checked into `slides/_datasets/`, but most are fetched over the network.

These links point to a personal Dropbox account. If a link is revoked, expires, or the underlying file is moved or renamed, the affected notebooks will fail to load their data, and the links inside those notebooks have to be updated. If you hit a download error, that is the first thing to check.

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the notebook/Jupytext conventions, slide authoring guidelines and build details.

## License

Only the content that Milton Pividori wrote or made alone is licensed: his text, slides and figures under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (see [`LICENSE-CONTENT`](LICENSE-CONTENT)), and his code under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) (see [`LICENSE-CODE`](LICENSE-CODE)). Everything else is included for educational purposes, is **not** licensed here, and all rights stay with its authors.

| Material | Notebooks in `slides/` | License |
|---|---|---|
| By Milton Pividori | `journal_club-*`; `lecture09-multiple_testing_permutations`; `lecture09-gwas-hands_on-empty`; `lecture10-Python-deep-learning-empty`; the hands-on notebooks of lectures 03, 06, 07 and 08 | CC BY 4.0 (text, own figures), CC0 (code) |
| Based on [Applied Machine Learning (Cornell CS5785)](https://github.com/kuleshov/cornell-cs5785-2024-applied-ml), by Volodymyr Kuleshov | The lecture notebooks of 01, 02, 03, 05, 06, 07, 08 and 10; `lecture02-hands_on-empty` | Only Milton Pividori's additions, as above. The text, code and figures from the Cornell course are not licensed here |
| Co-authored with, or based on slides by, Lauren Vanderlinden | `lecture04-*`; the hands-on notebooks of lecture 05; `lecture09-Python-hands_on-permutations`; `lecture09-R-hands_on-permutations`; `lecture09-lecture_code-R` | Not licensed here |
| Third-party figures, screenshots and logos | Any notebook | Not licensed here; their original terms apply |

A few passages from the Cornell course also appear in the hands-on notebooks of lectures 06, 07, 08 and 10; they are not licensed here either.

If you hold the rights to something in this repository and want it removed or credited differently, please [open an issue](https://github.com/pivlab/cu-cpbs-7602/issues).

## Software maintenance

### Updating the conda environment

`conda-lock.yml` is currently in sync with `environment.yml`, so it does not need to be
regenerated. After *changing* `environment.yml`, regenerate it with:

```bash
conda-lock -f environment.yml -p linux-64 -p osx-64 -p win-64
```

**Before regenerating, be aware that the macOS platforms currently fail to solve.**
`osx-arm64` has never worked, and `osx-64` no longer solves either: packages such as
`r-dbscan` and `rpy2` require `__osx >= 10.13`, which the virtual `__osx` package
`conda-lock` supplies does not satisfy. `linux-64` and `win-64` both still solve cleanly.

The committed `conda-lock.yml` was generated while `osx-64` still worked and contains
valid entries for it, so **regenerating today would silently drop macOS support from the
lock file**. Until the `conda-lock`/`mamba` toolchain is sorted out, macOS users can build
the environment directly from `environment.yml` (see [Setup](#setup)).
