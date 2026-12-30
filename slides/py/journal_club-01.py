# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: all,-execution,-papermill,-trusted
#     notebook_metadata_filter: -jupytext.text_representation.jupytext_version
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown] colab_type="text" editable=true id="i_f5u2x9nn6I" slideshow={"slide_type": "slide"} tags=[]
# <style type="text/css">
# .reveal h1 {
#     font-size: 2em;
# }
# </style>
#
# <left><img width=25% src="img/cu_logo.svg"></left>
#
# # Journal Club 01: Cluster Analysis of diabetes patients
#
# __Milton Pividori__<br>Department of Biomedical Informatics<br>University of Colorado Anschutz Medical Campus

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Announcements
#
# * **Lecture 03, hands-on exercise**:
#   * New R version (*importance* of providing feedback!)
#   * Slightly new Python version (minor changes)

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Agenda
#
# ### Part 1 (first hour): Journal club
#
# ### Part 2 (second hour): Assignment 01

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ## Modality for journal club
#
# ### Before
#   * Everyone reads the entire paper
#   * Everyone submits a *brief document*:
#     * Write brief responses to 3-4 guiding questions
#     * You pick the questions; make sure to focus on different aspects
#     * Email Milton _and_ TA with subject *"CPBS 7602 - Journal Club 01"*

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# ## Modality for journal club
#
# ### During
# #### Step 1: each student is assigned a theme or question cluster
# * <u>Motivation analyst</u> (goals, motivation, take-home message)
#   * Example: Summarize study aims and big-picture context
# * <u>Methods detective</u> (three things learned, unclear aspects)
#   * Example: Highlight a technical point and explain or question it
# * <u>Data skeptic</u> (figures, tables, data interpretation)
#   * Example: Challenge whether data support the conclusions
# * <u>Supplemental scout</u> (supplemental data, source code, missing information)
#   * Example: Present 1 interesting supplemental figure/table
# * <u>Future thinker</u> (orthogonal analyses, implications for own work)
#   * Example: Suggest extensions or new ideas

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Now we randomly assign a role for each student:

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
import random

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
groups = [
    "Motivation analyst",
    "Methods detective",
    "Data skeptic",
    "Supplemental scout",
    "Future thinker"
]

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
# Student 1's name
chosen_group = random.choice(groups)
print(f"Group: {chosen_group}")

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
# Student 2's name
chosen_group = random.choice(groups)
print(f"Group: {chosen_group}")

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# ## Modality for journal club
#
# ### During
# #### Step 2: discussion
# * <u>Opening summary</u> (0-5 min): a student moderator summarizes the paper
# * <u>Motivation & Methods</u> (5-25 min): "Motivation Analyst" and "Methods Detective" groups lead discussion
# * <u>Data & Interpretation</u> (25-45 min): "Data Skeptic" and "Supplemental Scout" discuss results
# * <u>Extensions & Reflection</u> (45-60 min): "Future Thinker" group presents ideas
# * <u>Wrap-up & synthesis</u> (60-70 min): Summarize key takeaways

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# ## Journal club: 10 questions to discuss
#
# <div style="font-size: small;">
#   <ol>
#     <li>What are the goals of the study? What is the motivation?</li>
#     <li>In your own words, what is the take home message of this paper? i.e. what do you hope to remember about this work?</li>
#     <li>List 3 things you learned that you didn't know before. These can be about background, methods, or anything else.</li>
#     <li>List the things you didn't understand about the paper (so you can follow up).</li>
#     <li>What's the most important or interesting thing you saw in the supplemental data?</li>
#     <li>Are the data presented in a manner that allows you to interpret them? Is any relevant information missing? Are the figures clear and/or quantified?</li>
#     <li>If you look at the data (figures and tables) alone, do you reach the same conclusions as the authors do? Do the data suggest an alternative explanation?</li>
#     <li>Suggest at least one orthogonal analysis not in the paper that might strengthen the results or might have been included instead.</li>
#     <li>Does this paper make you think differently about your own project or experiments? If so, make note.</li>
#     <li>What topic did this paper make you want to read more about?</li>
#   </ol>
# </div>
#

# %% editable=true slideshow={"slide_type": "skip"} tags=[]
