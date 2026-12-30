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

# %% [markdown] colab_type="text" editable=true id="i_f5u2x9nn6I" slideshow={"slide_type": ""} tags=[]
# <style type="text/css">
# .reveal h1 {
#     font-size: 2em;
# }
# </style>
#
# ![cu_logo.png](attachment:92529bb8-d574-495a-8bbc-d55dcf728b9a.png)
#
# # Lecture 7, hands-on: Applying Dimensionality Reduction Techniques
# *(CPBS 7602: Introduction to Big Data in the Biomedical Sciences)*
#
# By __Milton Pividori__<br>Department of Biomedical Informatics<br>University of Colorado Anschutz Medical Campus

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# # Reading Material

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# From the scikit-learn documentation:
#
# * [Matrix factorization approaches](https://scikit-learn.org/stable/modules/decomposition.html) (like PCA).
# * [Manifold learning](https://scikit-learn.org/stable/modules/manifold.html) (like TSNE).

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# # PCA In-Depth
# (Adapted from [PyCon 2015 scikit-learn tutorial](https://github.com/jakevdp/sklearn_pycon2015) by Jake VanderPlas)
#
# **PCA** is an extremely useful linear dimensionality reduction technique.
# PCA is a very powerful unsupervised method for *dimensionality reduction* in data.
# It looks for directions in the data with the most variance.
#
# Useful to explore data, visualize data, and discern relationships.
#
# It's easiest to visualize by examining a two-dimensional dataset:

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sns.set()

np.random.seed(1)
X = np.dot(np.random.random(size=(2, 2)), np.random.normal(size=(2, 200))).T
plt.plot(X[:, 0], X[:, 1], "o")
plt.axis("equal")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# We can see that there is a definite trend in the data. PCA seeks to find the **principal axes** in the data and explain how important those axes are in describing the data distribution:

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
pca.fit(X)
print(f"Explained variance: {pca.explained_variance_}")
print(f"Explained variance (ratio): {pca.explained_variance_ratio_}")
print(f"Principal components:\n{pca.components_}")

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
plt.plot(X[:, 0], X[:, 1], "o", alpha=0.5)
for length, vector in zip(pca.explained_variance_ratio_, pca.components_):
    v = vector * 3 * np.sqrt(length)
    plt.plot([0, v[0]], [0, v[1]], "-k", lw=3)
plt.axis("equal")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Notice that one vector is longer than the other. In a sense, this tells us that that direction in the data is somehow more "important" than the other direction.
# The explained variance quantifies this measure of "importance" in direction.
#
# Another way to think of it is that the second principal component could be **completely ignored** without much loss of information! Let's see what our data looks like if we only keep 95% of the variance:

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
clf = PCA(n_components=0.95)  # keep 95% of variance
X_trans = clf.fit_transform(
    X
)  # this is fitting the data, and performing the "encoding" or projection of it
print(X.shape)
print(X_trans.shape)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# See above that the explained variance ratio reaches 97% just with the first component.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# By specifying that we want to throw away 5% of the variance, the data is now compressed by a factor of 50%! Let's see what the data looks like after this compression:

# %% editable=true slideshow={"slide_type": ""} tags=[]
X_new = clf.inverse_transform(X_trans)  # this does the "decoding"

# %% editable=true slideshow={"slide_type": ""} tags=[]
X_new.shape

# %% editable=true slideshow={"slide_type": ""} tags=[]
X.shape

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
plt.plot(X[:, 0], X[:, 1], "o", alpha=0.2)
plt.plot(X_new[:, 0], X_new[:, 1], "ob", alpha=0.8)
plt.axis("equal")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# The light points are the original data, while the dark points are the projected version. We see that after truncating 5% of the variance of this dataset and then reprojecting it, the "most important" features of the data are maintained, and we've compressed the data by 50%.
#
# This is the sense in which "dimensionality reduction" works: if you can approximate a data set in a lower dimension, you can often have an easier time visualizing it or fitting complicated models to the data.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## PCA on Iris Flowers

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# We load the iris dataset:

# %% editable=true slideshow={"slide_type": ""} tags=[]
from sklearn import datasets

iris = datasets.load_iris()
X, y = iris.data, iris.target

# %% editable=true slideshow={"slide_type": ""} tags=[]
X.shape

# %% editable=true slideshow={"slide_type": ""} tags=[]
y.shape

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Now, let's apply PCA to the data:

# %% editable=true slideshow={"slide_type": ""} tags=[]
pca = PCA(n_components=2)
pca.fit(X)
X_reduced = pca.transform(X)
print("Reduced dataset shape:", X_reduced.shape)

# %% editable=true slideshow={"slide_type": ""} tags=[]
sns.scatterplot(
    x=X_reduced[:, 0],
    y=X_reduced[:, 1],
    linestyle="",
    marker="o",
    hue=y,
    palette="deep",
)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Let's see how features are combined (linearly) to create each principal component:

# %% editable=true slideshow={"slide_type": ""} tags=[]
print("Meaning of the 2 components:\n")
for i, component in enumerate(pca.components_):
    print(f"PC #{i}: ", end="")
    print(
        " + ".join(
            "%.3f x %s" % (value, name)
            for value, name in zip(component, iris.feature_names)
        )
    )

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# **Question:** What does this mean?

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# _Answer_: add answer

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# # Non-Negative Matrix Factorization (NMF or NNMF)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# From the scikit-learn documentation [here](https://scikit-learn.org/dev/modules/decomposition.html#non-negative-matrix-factorization-nmf-or-nnmf):
#
# > NMF is an alternative approach to decomposition that assumes that the data and the components are non-negative. NMF can be plugged in instead of PCA or its variants, in the cases where the data matrix does not contain negative values.
#
# Let's use [NMF](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.NMF.html) and compare the results.

# %% editable=true slideshow={"slide_type": ""} tags=[]
# NMF needs the data to be non-negative
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
X_non_negative = scaler.fit_transform(X)

# %% editable=true slideshow={"slide_type": ""} tags=[]
X_non_negative.shape

# %% editable=true slideshow={"slide_type": ""} tags=[]
from sklearn.decomposition import NMF

nmf = NMF(n_components=2, max_iter=1000)
nmf.fit(X_non_negative)
X_nmf_reduced = nmf.transform(X_non_negative)

# %% editable=true slideshow={"slide_type": ""} tags=[]
nmf.components_

# %% editable=true slideshow={"slide_type": ""} tags=[]
sns.scatterplot(
    x=X_nmf_reduced[:, 0],
    y=X_nmf_reduced[:, 1],
    linestyle="",
    marker="o",
    hue=y,
    palette="deep",
)

# %% editable=true slideshow={"slide_type": ""} tags=[]
print("Meaning of the 2 components:\n")
for i, component in enumerate(nmf.components_):
    print(f"LV #{i}: ", end="")
    print(
        " + ".join(
            "%.3f x %s" % (value, name)
            for value, name in zip(component, iris.feature_names)
        )
    )

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# **Question:** How does this compare with PCA?

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# _Answer_: add answer

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# # Dataset 1

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Load dataset. Feature names have the format "f[NUMBER]". Column "labels", if present, are the true labels/clusters.

# %% editable=true slideshow={"slide_type": ""} tags=["remove_output"]
# load dataset
import pandas as pd

data = pd.read_csv(
    "https://www.dropbox.com/scl/fi/8elyky9mtq9nser82xk05/dataset01.tsv?rlkey=wlue2ejkkyen8ghdxah6yqso2&st=n9x9muq9&dl=1",
    sep="\t",
)

# %% editable=true slideshow={"slide_type": ""} tags=["remove_output"]
data_labels = data.pop("labels")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Exercise 1

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Apply PCA and plot the projected data.

# %% editable=true slideshow={"slide_type": ""} tags=["remove_output"]
# add code

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Exercise 2

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# What happens if we apply KMeans on the PCA projection of this data? This is what you did in lecture 3's hands-on exercise (code below for your convenience).
#
# Complete the code below and run it.

# %% editable=true slideshow={"slide_type": ""} tags=["remove_output"]
# Change the code below to use the PCA projected data
X = np.array([])

# %% editable=true slideshow={"slide_type": ""} tags=["remove_output"]
from scipy.spatial.distance import pdist
from sklearn import cluster
from sklearn.metrics import adjusted_rand_score as ari

np.random.seed(0)

Ks = range(2, 11)
n_reps = 10
cluster_labels = []
pairwise_ari = []
centroid_positions = {}
stability_scores = []

for k in Ks:
    labels = []
    centroids = []

    for _ in range(n_reps):
        model = cluster.KMeans(n_clusters=k, n_init="auto")
        labels.append(model.fit_predict(X))
        centroids.append(model.cluster_centers_)

    cluster_labels.append(labels)
    centroid_positions[k] = centroids

    # Compute pairwise adjusted Rand index (ARI) for stability
    ari_distances = pdist(labels, metric=ari)
    pairwise_ari.append(ari_distances)
    stability_scores.append(ari_distances.mean())

plt.plot(Ks, stability_scores, marker=".", linestyle="-", markersize=15)
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Stability Score")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# **Question:** how does this compare with your solution from the lecture03's hands-on exercise?

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Exercise 3

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# What do the principal components mean? How are original features combined by PCA?

# %% editable=true slideshow={"slide_type": ""} tags=["remove_output"]
# add code

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# **Question:** Does NMF help improve interpretation?

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Exercise 4: Incremental PCA

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# From the scikit-learn documentation:
#
# > Incremental principal component analysis (IPCA) is typically used as a replacement for principal component analysis (PCA) when the dataset to be decomposed is too large to fit in memory.
#
# Use [Incremental PCA](https://scikit-learn.org/dev/auto_examples/decomposition/plot_incremental_pca.html) and compare the results.

# %% editable=true slideshow={"slide_type": ""} tags=["remove_output"]
# add code

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# # Dataset 2

# %% editable=true slideshow={"slide_type": ""} tags=["remove_output"]
from sklearn.datasets import make_circles

data, data_labels = make_circles(
    n_samples=1_000, factor=0.3, noise=0.05, random_state=0
)

# %% editable=true slideshow={"slide_type": ""} tags=["remove_output"]
sns.scatterplot(x=data[:, 0], y=data[:, 1], hue=data_labels)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Exercise 5

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Apply PCA and plot the projected data.

# %% editable=true slideshow={"slide_type": ""} tags=["remove_output"]
# add code

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# **Question:** What is going to happen if we apply Logistic Regression to predict the labels in the PCA projection? Is it going to help us?

# %% editable=true slideshow={"slide_type": ""} tags=["remove_output"]
# add code

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Exercise 6

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# **Question:** Would MDS or TSNE help us in the previous prediction problem with Logistic Regression?

# %% editable=true slideshow={"slide_type": ""} tags=["remove_output"]
# add code

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Exercise 7: Kernel PCA

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# **Question:** Would KernelPCA help us in the previous prediction problem with Logistic Regression?
#
# *Tip:* Look at the [KernelPCA guide](https://scikit-learn.org/dev/modules/decomposition.html#kernel-principal-component-analysis-kpca) and try a `gamma` value larger than 1.0 (default).

# %% editable=true slideshow={"slide_type": ""} tags=["remove_output"]
# add code

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# # Dataset 3: Handwritten Digits
# (Adapted from scikit-learn guide [here](https://scikit-learn.org/dev/auto_examples/manifold/plot_lle_digits.html#sphx-glr-auto-examples-manifold-plot-lle-digits-py))

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Load the digits dataset and plot some examples:

# %% editable=true slideshow={"slide_type": ""} tags=["remove_output"]
from sklearn.datasets import load_digits

digits = load_digits(n_class=6)
X, y = digits.data, digits.target
n_samples, n_features = X.shape

# %% editable=true slideshow={"slide_type": ""} tags=["remove_output"]
import matplotlib.pyplot as plt

fig, axs = plt.subplots(nrows=10, ncols=10, figsize=(6, 6))
for idx, ax in enumerate(axs.ravel()):
    ax.imshow(X[idx].reshape((8, 8)), cmap=plt.cm.binary)
    ax.axis("off")
_ = fig.suptitle("A selection from the 64-dimensional digits dataset", fontsize=16)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# This is a helper function to visualize results:

# %% editable=true slideshow={"slide_type": ""} tags=["remove_output"]
# Helper function to plot embedding
import numpy as np
from matplotlib import offsetbox
from sklearn.preprocessing import MinMaxScaler


def plot_embedding(X, title):
    _, ax = plt.subplots()
    X = MinMaxScaler().fit_transform(X)

    for digit in digits.target_names:
        ax.scatter(
            *X[y == digit].T,
            marker=f"${digit}$",
            s=60,
            color=plt.cm.Dark2(digit),
            alpha=0.425,
            zorder=2,
        )
    shown_images = np.array([[1.0, 1.0]])  # just something big
    for i in range(X.shape[0]):
        # plot every digit on the embedding
        # show an annotation box for a group of digits
        dist = np.sum((X[i] - shown_images) ** 2, 1)
        if np.min(dist) < 4e-3:
            # don't show points that are too close
            continue
        shown_images = np.concatenate([shown_images, [X[i]]], axis=0)
        imagebox = offsetbox.AnnotationBbox(
            offsetbox.OffsetImage(digits.images[i], cmap=plt.cm.gray_r), X[i]
        )
        imagebox.set(zorder=1)
        ax.add_artist(imagebox)

    ax.set_title(title)
    ax.axis("off")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Exercise 8

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Apply PCA, MDS, and TSNE to this data: `X` and `y`. Which one seems to do better?

# %% editable=true slideshow={"slide_type": ""} tags=["remove_output"]
# add code

# %% editable=true slideshow={"slide_type": ""} tags=[]
