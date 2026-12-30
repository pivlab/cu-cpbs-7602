# -*- coding: utf-8 -*-
# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: all,-execution,-papermill,-trusted
#     notebook_metadata_filter: -jupytext.text_representation.jupytext_version
#     text_representation:
#       extension: .R
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: R
#     language: R
#     name: ir
# ---

# %% [markdown] colab_type="text" editable=true id="i_f5u2x9nn6I" slideshow={"slide_type": ""} tags=[]
# <style type="text/css">
# .reveal h1 {
#     font-size: 2em;
# }
# </style>
#
# ![image.png](attachment:20fa3a6e-2c8e-43f2-af38-850b6a5587cb.png)
#
# # Lecture 3, hands-on: $K$-Means (R version)
# *(CPBS 7602: Introduction to Big Data in the Biomedical Sciences)*
#
# By __Milton Pividori__<br>Department of Biomedical Informatics<br>University of Colorado Anschutz Medical Campus

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# # Goals
# * Identify the components of an unsupervised learning problem.
# * Use R for clustering analysis and familiarize yourself with clustering packages.
# * Basic understanding of centroid-based algorithms ($k$-means) and other algorithms.
# * Clustering in practice: feature scaling and interpretability.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# # Reading Material

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Check out different resources and documentation for clustering in R.
#
# * [Cluster analysis in R](https://www.datanovia.com/en/blog/cluster-analysis-in-r-simplified-and-enhanced/):
#   * Introduction to **different clustering methods** in R.
#   * Clustering **performance evaluation**:
#     * **When we know** the ground-truth (external metrics):
#       * Based on Rand Index, such as ARI (Adjusted Rand Index).
#       * Based on mutual information, such as NMI (Normalized Mutual Information).
#     * **When we don't know** the ground-truth (internal metrics):
#       * Silhouette coefficient
#       * Calinski-Harabasz Index
#       * Davies-Bouldin Index

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# # Modules

# %% editable=true slideshow={"slide_type": ""} tags=[]
# load modules

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# # Dataset 1

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Load dataset. Feature names have the format `f[NUMBER]`. The column "labels", if present, contains the true labels/clusters.

# %% editable=true slideshow={"slide_type": ""} tags=[]
# load dataset
data <- read.table(
  "https://www.dropbox.com/scl/fi/8elyky9mtq9nser82xk05/dataset01.tsv?rlkey=wlue2ejkkyen8ghdxah6yqso2&st=n9x9muq9&dl=1",
  sep = "\t",
  header = TRUE
)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Question 1

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# How many objects ($n$) and features ($d$) are in this dataset?

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# _Answer_: add answer

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Question 2

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Does this dataset have the ground truth (or "true") labels/clusters?
# How many clusters are present in this ground truth, and how many objects are in each "true" cluster?
# If we ran a clustering algorithm on the data, which metrics can we use to measure performance given the data?

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# _Answer_: add answer

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Question 3

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# We want to understand whether there is some structure among the objects in the data.
# Perform a cluster analysis using $K$-Means to answer the following questions:
# 1. Are there stable clusters in the data?
# 2. What are the optimal parameters of a $K$-Means model that maximize the agreement with the true labels? Use at least two different metrics to compare the true labels with the $K$-Means labels.
# 3. Do clustering solutions in 1. and 2. coincide? Why or why not?

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# _Answer_: add answer

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Question 4

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Use at least two internal metrics to measure the quality of the clustering solutions.
#
# 1. Do they match with the true labels? Why?
# 2. Do they match among themselves?

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# _Answer_: add answer

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Question 5

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Explore the different features of the dataset and find the top ones that are most helpful to capture the true labels in the data. Answer the following questions:
#
# 1. Create 2D scatterplots of the data using all possible combinations of feature pairs. _Tip:_ Look at the [`ggpairs`](https://ggobi.github.io/ggally/reference/ggpairs.html) function in `GGally`.
# 1. What are the most important features that the algorithm used to accurately cluster the data? Are some features more important than others?
# 1. Create a 2-dimensional plot using the two top features you found. Include the true labels and centroids learned by $K$-Means using the $K$ with the most accurate solution.
# 1. Related to the second question: think about some approaches that could be used to automatically learn the most important features that are driving clustering results.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# _Answer_: add answer

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Question 6

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Let's assume that our dataset's objects are people and its features include measurements such as height (in meters, with values such as `1.55` or `1.95`) and year of birth (such as `1945` or `2001`). Clearly, these two features have different scales. Let's simulate that in our dataset:

# %% editable=true slideshow={"slide_type": ""} tags=[]
# let's see what are the stats across features in the original data
summary(data)

# %% editable=true slideshow={"slide_type": ""} tags=[]
data_scaled <- data

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Helper function for min-max scaling
minmax_scale <- function(x, new_min, new_max) {
  (x - min(x)) / (max(x) - min(x)) * (new_max - new_min) + new_min
}

# %% editable=true slideshow={"slide_type": ""} tags=[]
# f6 will be height
data_scaled$f6 <- minmax_scale(data$f6, 1.2, 2.05)

# and f7 will be year of birth
data_scaled$f7 <- ceiling(minmax_scale(data$f7, 1945, 2001))

# %% editable=true slideshow={"slide_type": ""} tags=[]
# let's verify the stats/ranges of our new features
summary(data_scaled)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# It can be seen that the mean, standard deviation, minimum, and maximum values are very different now when we compare the features.
#
# 1. How does our clustering approach perform in this new dataset?
# 2. Why is this happening? How can we fix it? *Tip:* take a look at the preprocessing functions in R. Try the [scale](https://www.rdocumentation.org/packages/base/versions/3.6.2/topics/scale) function.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# _Answer_: add answer

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# # Dataset 2

# %% editable=true slideshow={"slide_type": ""} tags=[]
# load dataset
data <- read.table(
  "https://www.dropbox.com/scl/fi/mfllucl6fu2awou5hg90p/dataset02.tsv?rlkey=vcbr61pr5159qo4ynh49vpq4o&st=gec1pm6r&dl=1",
  sep = "\t",
  header = TRUE
)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Previous Questions 1-5

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Answer the same questions as for Dataset 1.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Question 1

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# _Answer_: add answer

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Question 2

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# _Answer_: add answer

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Question 3

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# _Answer_: add answer

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Question 4

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# _Answer_: add answer

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Question 5

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# _Answer_: add answer

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# # Dataset 3

# %% editable=true slideshow={"slide_type": ""} tags=[]
# load dataset
data <- read.table(
  "https://www.dropbox.com/scl/fi/2wtandc0jofhw0i4ivh1v/dataset03.tsv?rlkey=jtv6zbpaw0c5v70kd73uj2ccs&st=mkv2zlzs&dl=1",
  sep = "\t",
  header = TRUE
)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Previous Questions 1-5

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Answer the same questions as for Dataset 2.
#
# **In addition**, answer Question 7 below for this dataset.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Question 1

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# _Answer_: add answer

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Question 2

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# _Answer_: add answer

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Question 3

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# _Answer_: add answer

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Question 4

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# _Answer_: add answer

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Question 5

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# _Answer_: add answer

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Question 7

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# As you probably guessed after answering Question 5 (Dataset 3) and making the plot, this dataset has an unusual structure: it has two concentric circles (or rings).
# These complex datasets are used to test different clustering and classification algorithms with different degrees of difficulty.
#
# So here you have the **first question**:
# 1. $K$-Means cannot capture this structure. Why not?
#
# Now, let's try to answer Questions 3-5 but using different clustering algorithms and explore different parameters.
# Some suggestions are:
# * **Spectral Clustering**:
#   * It computes a low-dimensional embedding of the input data where the complex data structures (such as the rings) are more apparent. Then it applies $K$-Means on this embedding.
#   * A suggestion on how to run it:
#
#     ```r
#         specc(X, centers = k)
#     ```
#
#     You can try different parameters such as `kernel` (default is "rbfdot").
# * **DBSCAN**:
#   * This algorithm is very different from $K$-Means. It is not centroid-based, but density-based. Some analyses, such as Consensus Index, are not directly applicable here.
#   * The most important parameter is `eps`: make sure you use values around `0.30` for this dataset. One way to generate values in an interval is to use `seq(0.20, 0.50, length.out = 10)`
#   * A suggestion on how to run it:
#
#     ```r
#         dbscan(X, eps = eps_val, minPts = 5)
#     ```
#
# * **Hierarchical clustering**:
#   * This is a classic algorithm, very popular.
#   * In addition to returning a single, flat partition, hierarchical clustering can produce a hierarchy of partitions, where clusters are subsequently divided into smaller ones. This hierarchical structure might be very useful in particular problems where we expect this data structure.
#   * The main parameter, in addition to the number of clusters, is the `method` that determines how to merge clusters.
#   * A suggestion on how to run it:
#
#     ```r
#         hclust_model <- hclust(dist(X), method = "single")
#         part <- cutree(hclust_model, k = k)
#     ```
#
# Then also answer these **other questions**:
#
# 2. Were you successful with a different clustering algorithm? Which one?
# 3. Why did the new algorithm work?

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# _Answer_: add answer

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Spectral Clustering

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# #### Question 3

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# #### Question 4

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# #### Question 5

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### DBSCAN

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# #### Question 3

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# #### Question 4

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# #### Question 5

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Hierarchical Clustering

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# #### Question 3

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# #### Question 4

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# #### Question 5
