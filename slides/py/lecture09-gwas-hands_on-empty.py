# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: all,-execution,-papermill,-trusted
#     formats: ipynb,py//py:percent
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

# %% [markdown] colab_type="text" editable=true id="i_f5u2x9nn6I" slideshow={"slide_type": ""} tags=[]
# <style type="text/css">
# .reveal h1 {
#     font-size: 2em;
# }
# </style>
#
# ![cu_logo.png](attachment:92529bb8-d574-495a-8bbc-d55dcf728b9a.png)
#
# # Lecture 9, hands-on: Applying Multiple Testing Correction Methods
# *(CPBS 7602: Introduction to Big Data in the Biomedical Sciences)*
#
# By __Milton Pividori__<br>Department of Biomedical Informatics<br>University of Colorado Anschutz Medical Campus

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Reading Material
#
# - [statsmodels.stats.multitest documentation](https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html)
# - [scipy.stats documentation](https://docs.scipy.org/doc/scipy/reference/stats.html)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Setup

# %% editable=true slideshow={"slide_type": ""} tags=[]
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests

np.random.seed(42)

# Set plot style
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = [12, 5]

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ---
# ## Exercise 1: Download GWAS on childhood-onset asthma

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Download the GWAS results for childhood-onset asthma (file `asthma_children.logistic.assoc.tsv.gz`) from this [Zenodo archive](https://zenodo.org/records/3248979), and load it into a DataFrame.
#
# The file contains assocations across millions of SNPs (sigle nucleotide polymorphisms) and childhood-onset asthma.
# The file might be too big for your laptop/computer; for the purpose of this exercise, you take subsample the data (just make sure you have a few thousand SNPs, ideally, from different chromosomes).
# Identify the column with SNP information and pvalue.

# %% editable=true slideshow={"slide_type": ""} tags=[]
# add code

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ---
# ## Exercise 2: How many significant SNP-trait associations?
#
# Use `statsmodels.stats.multitest.multipletests` to apply each correction method with $\alpha = 0.05$.
#
# Then, use the standard GWAS threshold for significant associations: `p-value < 5e-8`
#
# **Question:** why do we use a custom p-value to reject the null in GWAS?

# %% editable=true slideshow={"slide_type": ""} tags=[]
# add answer

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ---
# ## Exercise 3: Create Manhattan plot and QQplot

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# A [Manhattan plot](https://en.wikipedia.org/wiki/Manhattan_plot) is a standard way of visualizing GWAS results.
# It allows to quickly observe which regions of the genome (x-axis) are significantly associated with a trait of interest (y-axis).
#
# You have different options:
# 1. Implement it with [matplotlib](https://python-graph-gallery.com/manhattan-plot-with-matplotlib/) (good to understand how it works)
# 2. Use a package
# 3. Use interactive plots (like [dash_bio](https://plotly.com/python/manhattan-plot/) via [plotly](https://plotly.com/python/))
#
# **Question:** Does it look like in the [original publication](https://pmc.ncbi.nlm.nih.gov/articles/PMC6534440/)?

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Option 1: with matplotlib

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# #### Manhattan plot

# %% editable=true slideshow={"slide_type": ""} tags=[]
# add code

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# #### QQ plot

# %% editable=true slideshow={"slide_type": ""} tags=[]
# add code

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Option 2: with a package

# %% editable=true slideshow={"slide_type": ""} tags=[]
from qmplot import manhattanplot, qqplot

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# #### Manhattan plot

# %% editable=true slideshow={"slide_type": ""} tags=[]
# function documentation:
# # manhattanplot?

# %% editable=true slideshow={"slide_type": ""} tags=[]
# add code

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# #### QQ plot

# %% editable=true slideshow={"slide_type": ""} tags=[]
# function documentation:
# # qqplot?

# %% editable=true slideshow={"slide_type": ""} tags=[]
# add code

# %% editable=true slideshow={"slide_type": ""} tags=[]
