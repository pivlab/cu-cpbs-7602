# Slides for CPBS 7602: Introduction to Big Data in the Biomedical Sciences

There are four types of files you can obtain from this folder. These contain all the materials shown in the lectures.
* Executable notebooks in `*.ipynb` format.
* Slides used in the lectures, in HTML format and powered by Reveal.js: `*.slides.html`
* Portable course notes in `*.html` format; images are embedded in the notes.
* Portable `*.pdf` files.

All four types of files have the same content, they're just in a different format.

The Jupyter notebooks are fully interactive and you can use them to regenerate all the materials for the course.

## Building the materials

Activate the course environment first (see the setup instructions in the [top-level README](../README.md)):

```bash
conda activate cu-cpbs-7602
```

Then use the provided Makefile to generate everything:
```
make all
```

If you want to generate each type of file separately, you can type
```
make notes
make slides
make pdfs
```

You can also generate specific files, e.g.:
```
make lecture10-deep-learning.slides.html
```

Higher-quality PDF slides can be produced with [decktape](https://github.com/astefanutti/decktape) (installed separately with `npm install -g decktape`):
```
make slides-decktape
```

To reset the repo and remove the generated files, do this:
```
make clean
```

The first build of any `*.slides.html` target clones [reveal.js](https://github.com/hakimel/reveal.js) into `slides/reveal.js/`; the folder is ignored by git.

## Issues

Currently, there are issues in linking images to the contents:
* The `*.slides.html` must be located in the same folder as the `img` folder in order to display images.
* The `*.pdf` files do not contain images due a limitation of `nbconvert`.

However, the `*.html` notes are fully portable.

## Feedback

Please send feedback to [Milton Pividori](https://pivlab.org/contact/)
