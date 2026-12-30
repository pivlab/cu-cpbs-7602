# Contributing

This document describes the conventions used in this repository: how notebooks
are stored and edited, how slides are authored, and how the generated materials
are built.

## Overview

This repository holds the public course materials for CPBS 7602, *Introduction
to Big Data in the Biomedical Sciences*, at the University of Colorado Anschutz
Medical Campus. The course covers machine learning applications in the
biomedical sciences.

The materials are organized around Jupyter notebooks that act both as
executable course content and as the source for slides, HTML notes and PDFs
generated with Reveal.js and `nbconvert`.

## Environment setup

See the [top-level README](README.md) for the recommended `conda-lock`-based
setup. The short version:

```bash
conda env create --name cu-cpbs-7602 --file environment.yml
conda activate cu-cpbs-7602

# needed only for PDF slide export
npm install -g decktape

# git hooks
pre-commit install
```

The environment uses Python 3.12 and R 4.4, with key dependencies including
JupyterLab 4.2, scikit-learn 1.5, pandas 2.2, matplotlib 3.9, seaborn 0.13 and
the tidyverse.

## Repository structure

```
.
├── slides/                       # Lecture notebooks and the build system
│   ├── lecture*.ipynb            # Lecture slides / notes
│   ├── journal_club-*.ipynb      # Journal club sessions
│   ├── *-hands_on-empty.ipynb    # Student versions of the exercises
│   ├── *-hands_on-solved.ipynb   # Solved exercises (lectures 04, 05 and 06 only)
│   ├── py/                       # Jupytext .py / .R pairs for every notebook
│   ├── img/                      # Images used in the slides
│   ├── _datasets/                # Small datasets committed to the repo
│   ├── custom_reveal.css         # Slide styling
│   ├── reveal-footer             # Custom Reveal.js initialization
│   ├── extract-markdown.py       # Markdown extraction for spell checking
│   ├── jupytext.toml
│   └── Makefile                  # Builds notes, slides and PDFs
├── utils/
│   └── run_nbs_server.sh         # Starts JupyterLab
├── environment.yml
├── conda-lock.yml
├── pyproject.toml                # Ruff configuration
└── .pre-commit-config.yaml
```

`slides/reveal.js/` is *not* vendored: the Makefile clones it on demand the
first time a `*.slides.html` target is built, and the folder is git-ignored.

### Private material

A separate private repository holds the instructor-only material:

* Solved hands-on notebooks for lectures 02, 03, 07, 08 and 09.
* Assignments, their solutions and grading guidelines.
* Dataset-generation tooling and reading-list PDFs.

The `*-hands_on-empty.ipynb` notebooks in this repository are **generated in
that private repository** (from the corresponding solved notebooks) and copied
here. Edit them there, not here.

Lectures 04, 05 and 06 are the exception: their solved hands-on notebooks are
published in this repository on purpose, and `slides/Makefile` explicitly
excludes them from the empty-notebook generation so they are never overwritten.

## Jupytext pairing

Every notebook is paired with a plain-text file using Jupytext's `py:percent`
format:

* Notebooks in `slides/` are paired with files in the
  corresponding `py/` subdirectory (`.py` for Python notebooks, `.R` for R
  notebooks).
* The pairing is configured in `slides/jupytext.toml`.
* Markdown cells are written as `# %% [markdown]`, code cells as `# %%`.
* A pre-commit hook keeps the `.ipynb` and `.py`/`.R` files in sync.

### Editing notebooks

**Always edit the `.py` / `.R` file in `py/`; never edit the `.ipynb` directly.**

To update an existing notebook:

1. Edit the paired file in `slides/py/`.
2. Sync it back to the notebook:
   ```bash
   conda run -n cu-cpbs-7602 jupytext --sync path/to/notebook.ipynb
   ```

Two things to keep in mind:

* Run `jupytext` inside the course environment (`conda run -n cu-cpbs-7602 …`,
  or activate the environment first).
* Pass the specific `.ipynb` file rather than syncing everything at once, and
  note that `--sync` requires the `.ipynb` file to already exist.

### Creating a new notebook

When the `.ipynb` does not exist yet, generate it from the text file:

```bash
conda run -n cu-cpbs-7602 jupytext --to notebook slides/py/your-file.py -o slides/your-file.ipynb

# for R notebooks
conda run -n cu-cpbs-7602 jupytext --to notebook slides/py/your-file.R -o slides/your-file.ipynb
```

After that first creation, `--sync` works as usual for subsequent edits.

## Slide authoring conventions

### Cell metadata

Cell headers in the `.py` files carry the notebook cell metadata:

```python
# %% [markdown] key1="value1" key2={"nested": "value"} tags=[]
```

For example:

```python
# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Slide Title
```

Slideshow types used in this course:

| `slide_type` | Meaning |
|---|---|
| `slide` | New slide |
| `subslide` | Vertical sub-slide |
| `fragment` | Content that appears incrementally |
| `skip` | Hidden from the slides |
| `notes` | Speaker notes |
| `-` | Continue on the same slide |

Two other tags are used by the build: `internal-remove` drops a cell from the
exported slides and notes, while `remove_cell` / `remove_output` control what is
stripped when generating the empty hands-on notebooks.

### Code cell font size

The font size of individual code cells in the slides can be controlled with
cell tags:

* `small-code` — smaller font (0.7em); useful for cells with long lines or a lot
  of code.
* `large-code` — larger font (1.3em); useful for emphasis or readability.

```python
# %% tags=["small-code"]
print("Some code with a longer line that needs smaller font to fit")

# %% tags=["large-code"]
x = 1
```

`nbconvert` turns these tags into the CSS classes `celltag_small-code` and
`celltag_large-code`, which are styled in `slides/custom_reveal.css`.

### Agenda slides

Each lecture includes an agenda slide, placed after the announcements /
introduction and before Part 1. **The agenda is brief and fits on a single
slide.**

* Use `### Part X:` headers (h3) for each major section.
* Add 2–3 short bullets per part describing the key topics.
* Format hands-on sections as `### Hands-on Exercise` with a single bullet
  describing what students will do.
* Use `slideshow={"slide_type": "slide"}`.

```python
# %% [markdown] slideshow={"slide_type": "slide"} editable=true tags=[]
# # Agenda
#
# ### Part 1: Topic Title
# - Key concept or subtopic 1
# - Key concept or subtopic 2
#
# ### Part 2: Topic Title
# - Key concept or subtopic 1
# - Key concept or subtopic 2
#
# ### Part 3: Topic Title
# - Key concept or subtopic 1
# - Key concept or subtopic 2
#
# ### Hands-on Exercise
# - Brief description of what students will do in the exercise
```

`slides/py/lecture01-introduction.py` is a good reference.

### Summary slides

Each Part of a lecture ends with a summary slide, placed right before the slide
that introduces the next Part. **The summary is concise and fits on a single
slide.** Its purpose is to recap the key concepts, help students consolidate
their understanding before moving on, and create natural break points in longer
lectures.

* Title the slide `# Summary: Part X` (h1).
* Use 4–6 concise bullets covering the main concepts.
* Start each bullet with a **bolded key term** followed by a brief description.
* Use `slideshow={"slide_type": "slide"}`.

```python
# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Summary: Part 1
#
# * **Overfitting (high variance):** Model fits training data perfectly but fails on new data
# * **Underfitting (high bias):** Model too simple to capture true signal
# * **Polynomial regression:** Demonstrates the tradeoff between model complexity and generalization
# * **Evaluation on holdout data:** Training error alone is insufficient; need separate test data
# * **Diagnosis:** Training error high → underfitting; gap between training and holdout error → overfitting
```

`slides/py/lecture04-statistical-testing.py` and
`slides/py/lecture06-model_evaluation.py` are good references.

## Building the materials

All build commands run from `slides/`:

```bash
cd slides/

make all              # HTML notes, Reveal.js slides and PDFs
make notes            # portable HTML notes (*.html), images embedded
make slides           # Reveal.js slides (*.slides.html)
make pdfs             # PDFs via nbconvert
make slides-decktape  # PDF slides via decktape (better quality)
make clean            # remove all generated files

# a single file
make lecture02-supervised-learning-classification.slides.html
```

`make empty-hands-on` regenerates the student versions of the hands-on
notebooks. In this public repository the list of solved notebooks it operates on
is empty by design (see [Private material](#private-material)), so the target is
a no-op here.

### Generation pipeline

* Notebooks → HTML notes: fully portable, images embedded.
* Notebooks → Reveal.js slides: require the `img/` folder alongside the output.
* Notebooks → PDFs via `nbconvert`: images are **not** included.
* Reveal.js slides → PDF slides via decktape: better quality.

The Makefile uses pattern rules, so `*.ipynb` maps to `*.slides.html`, `*.html`
and `*.pdf` targets.

### Empty hands-on notebook generation

The `*-hands_on-solved.ipynb` files are the source. The empty versions are
produced with `jupyter nbconvert` and `TagRemovePreprocessor`:

* cells tagged `remove_cell` are removed entirely;
* outputs of cells tagged `remove_output` are stripped.

## Code quality

The project uses [Ruff](https://docs.astral.sh/ruff/) for linting and
formatting, configured in `pyproject.toml`:

* Line length: 88 characters.
* Target: Python 3.8+ syntax (the environment itself runs 3.12).
* `display` is registered as a builtin (the Jupyter display function).
* Per-file ignores for slides and hands-on material:
  * `slides/py/*-hands_on-solved.py`: `E402` (module-level import not at top).
  * `slides/py/*-hands_on-empty.py`: `E402`, `F821` (undefined name).
  * `slides/py/lecture*.py`: `E402`.
  * `slides/py/*.py`: `B018` (useless expression — allows bare `display()` and
    trailing expressions used to render output).

```bash
ruff check .
ruff format .
```

## Pre-commit hooks

```bash
pre-commit install                 # install the hooks
pre-commit run --all-files         # run everything manually
pre-commit run ruff --all-files    # run a single hook
pre-commit run jupytext --all-files
```

The hooks check for merge-conflict markers, debug statements, mixed line
endings, case conflicts and TOML/YAML validity; run Ruff's linter and formatter;
and keep the Jupytext pairs in sync. `*.run.ipynb` files are excluded.

## Spell checking

`slides/extract-markdown.py` extracts markdown cells from a notebook so they can
be fed to `aspell`:

```bash
./slides/extract-markdown.py notebook.ipynb | aspell --mode=tex list
```

The Makefile wraps this in the `spellchecks` target (`make spellchecks` from
`slides/`, producing `*.spellcheck.txt`).

`aspell` is a system package, not part of the conda environment (it is not packaged
on conda-forge for every platform). Install it separately if you want to use this
target — `sudo apt install aspell aspell-en` on Debian/Ubuntu, `brew install aspell`
on macOS.

## Testing

There is no formal test suite. Changes are validated by:

1. Running the notebooks end to end to make sure they execute without errors.
2. Building the slides, notes and PDFs to verify the generation pipeline.
3. Letting the pre-commit hooks enforce code quality and Jupytext sync.

## Git workflow

* Main branch: `main`.
* Install the pre-commit hooks before committing; they are what keeps the
  `.ipynb` and `.py`/`.R` files consistent.
