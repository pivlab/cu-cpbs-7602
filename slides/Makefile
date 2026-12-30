#LECTURES:=lecture1 lecture2 lecture3 lecture4 lecture5b lecture6

NOTEBOOKS:=$(wildcard *.ipynb)

# The "empty" (student) versions of the hands-on notebooks are generated in the
# separate private repository, which holds the solved versions, and are copied
# into this repository. Lectures 04, 05 and 06 are the exception: their solved
# notebooks are published here on purpose, so they are filtered out below to
# avoid overwriting them with stripped-down "empty" versions.
NOTEBOOKS_HANDS_ON:=$(filter-out lecture04-% lecture05-% lecture06-%,$(wildcard *-hands_on-solved.ipynb))
NOTEBOOKS_HANDS_ON_EMPTY:=$(subst solved.ipynb,empty.ipynb,$(NOTEBOOKS_HANDS_ON))
SLIDES:=$(subst ipynb,slides.html,$(NOTEBOOKS))
SLIDES_DECKTAPE:=$(subst ipynb,slides.pdf,$(NOTEBOOKS))
HTML:=$(subst ipynb,html,$(NOTEBOOKS))
PDFS:=$(subst ipynb,pdf,$(NOTEBOOKS))
SPELLCHECKS:=$(subst ipynb,spellcheck.txt,$(NOTEBOOKS))

$(SLIDES): %.slides.html: %.ipynb reveal.js
	jupyter nbconvert $< --to slides --reveal-prefix reveal.js --TagRemovePreprocessor.remove_input_tags={\"to-remove\"} --TagRemovePreprocessor.remove_cell_tags={\"internal-remove\"} --output t
	cp t.slides.html $@
    # sed -i doesn't seem to work on my OSX version, using these temp files instead
    #
    # remove the imports Jupyter puts after the title
	sed '/<title>.*<\/title>/s/<script[^>]*><\/script>//g' t.slides.html > t1.html
    #
    # remove the last script initializing Reveal
	tac t1.html | sed '1,/<script>/d' | tac > t2.html
    #
    # put in our custom Reveal initialization
	cat reveal-footer >> t2.html
    #
	mv t2.html $@
	rm t.slides.html t1.html

# alternative slides via local reveal clone and decktape:
reveal.js:
    # update `branch` to upgrade reveal.js version
	git clone --depth 1 --branch 5.2.1 https://github.com/hakimel/reveal.js.git

%.slides-for-decktape.html: %.ipynb reveal.js
	jupyter nbconvert $< --to slides --reveal-prefix reveal.js --TagRemovePreprocessor.remove_input_tags={\"to-remove\"} --TagRemovePreprocessor.remove_cell_tags={\"internal-remove\"} --output t
	cp t.slides.html $@
    # sed -i doesn't seem to work on my OSX version, using these temp files instead
    #
    # remove the imports Jupyter puts after the title
	sed '/<title>.*<\/title>/s/<script[^>]*><\/script>//g' t.slides.html > t1.html
    #
    # remove the last script initializing Reveal
	tac t1.html | sed '1,/<script>/d' | tac > t2.html
    #
    # put in our custom Reveal initialization
	cat reveal-footer >> t2.html
    #
	mv t2.html $@
	rm t.slides.html t1.html

$(SLIDES_DECKTAPE): %.slides.pdf: %.slides-for-decktape.html
	decktape -s 1920x1600 reveal $< $@

$(HTML): %.html: %.ipynb
	jupyter nbconvert $< --to html_embed --TagRemovePreprocessor.enabled=True --TagRemovePreprocessor.remove_cell_tags internal-remove

$(PDFS): %.pdf: %.ipynb
	jupyter nbconvert $< --to pdf

$(NOTEBOOKS_HANDS_ON_EMPTY): %hands_on-empty.ipynb: %hands_on-solved.ipynb
	jupyter nbconvert $< --to notebook --TagRemovePreprocessor.enabled=True --TagRemovePreprocessor.remove_cell_tags remove_cell --TagRemovePreprocessor.remove_all_outputs_tags remove_output --output $@
	jupytext --sync $@

%.slides.ipynb: %.ipynb
	jupyter nbconvert $< --to notebook --TagRemovePreprocessor.enabled=True --TagRemovePreprocessor.remove_cell_tags internal-remove --output $@

%.spellcheck.txt: %.ipynb
	./extract-markdown.py $< | aspell --mode=tex list > $@

notes:
	make $(HTML)

slides:
	make $(SLIDES)

slides-decktape:
	make $(SLIDES_DECKTAPE)

pdfs:
	make $(PDFS)

empty-hands-on:
ifeq ($(strip $(NOTEBOOKS_HANDS_ON_EMPTY)),)
	@echo "Nothing to do: the solved hands-on notebooks and their generated 'empty' versions live in the private repository."
else
	make $(NOTEBOOKS_HANDS_ON_EMPTY)
endif

spellchecks:
	make $(SPELLCHECKS)

all-spellchecks.txt: spellchecks
	tail -n 10000 $(SPELLCHECKS) > $@

clean:
	rm -rf *.slides.html *.slides.ipynb *-for-decktape.html *.pdf *spellcheck.txt *_files

all:
	make notes slides pdfs
