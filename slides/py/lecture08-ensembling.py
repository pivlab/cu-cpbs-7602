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
# # Lecture 8: Ensembling
#
# __Milton Pividori__<br>Department of Biomedical Informatics<br>University of Colorado Anschutz Medical Campus

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Announcements
#
# * This is the last week of the course.
# * Tomorrow, **Tuesday, Dec 9**:
#   * **Journal Club 03** (roles were already assigned)
#   * **Assignment 3** will be uploaded.
#     * Due on Saturday, Dec 13, at 5 pm MT.
# * Wednesday, Dec 10: Multiple testing and permutations
# * Thursday, Dec 11: Introduction to Deep Learing and LLMs
# * Friday, Dec 12 (last day): Reproducibility in science

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Agenda
#
# ### Part 1: Bagging
# - Bootstrap aggregation technique
# - Reducing variance in high-variance models
#
# ### Part 2: Random Forests
# - Applying bagging to decision trees
#
# ### Part 3: Boosting
# - Combining weak learners
# - Reducing underfitting
#
# ### Part 4: Gradient Boosting
#
# ### Part 5: Cluster Ensembles
#
# ### Hands-on Exercise
# - Applying ensemble approaches to real datasets

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Part 1: Bagging
#
# Next, we are going to see a general technique to improve the performance of machine learning algorithms.
#
# We will then apply it to decision trees to define an improved algorithm.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Review: Overfitting
#
# Overfitting is one of the most common failure modes of machine learning.
# * A very expressive model (a high degree polynomial) fits the training dataset perfectly.
# * The model also makes wildly incorrect prediction outside this dataset, and doesn't generalize.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Recall this example, in which we take random samples around a true function.

# %% editable=true slideshow={"slide_type": "fragment"} tags=["to-remove"]
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures


def true_fn(X):
    return np.cos(1.5 * np.pi * X)


np.random.seed(0)
n_samples = 40
X = np.sort(np.random.rand(n_samples))
y = true_fn(X) + np.random.randn(n_samples) * 0.1

X_test = np.linspace(0, 1, 100)
plt.plot(X_test, true_fn(X_test), label="True function")
plt.scatter(X, y, edgecolor="b", s=20, label="Samples");

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Fitting High-Degree Polynomials
#
# Let's see what happens if we fit a high degree polynomial to random samples of 20 points from this dataset.

# %% editable=true slideshow={"slide_type": "subslide"} tags=[]
n_plots, X_line = 3, np.linspace(0, 1, 20)
plt.figure(figsize=(14, 5))
for i in range(n_plots):
    ax = plt.subplot(1, n_plots, i + 1)
    random_idx = np.random.randint(0, 30, size=(30,))
    X_random, y_random = X[random_idx], y[random_idx]

    polynomial_features = PolynomialFeatures(degree=6, include_bias=False)
    linear_regression = LinearRegression()
    pipeline = Pipeline([("pf", polynomial_features), ("lr", linear_regression)])
    pipeline.fit(X_random[:, np.newaxis], y_random)

    ax.plot(X_line, true_fn(X_line), label="True function")
    ax.plot(X_line, pipeline.predict(X_line[:, np.newaxis]), label="Model")
    ax.scatter(X_random, y_random, edgecolor="b", s=20, label="Samples", alpha=0.2)
    ax.set_xlim((0, 1))
    ax.set_ylim((-2, 2))
    ax.legend(loc="best")
    ax.set_title("Random sample %d" % i)

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # High-Variance Models
#
# Each small subset of the data that we train on results in a very different model.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# An algorithm that has a tendency to overfit is also called *high-variance*, because it outputs a predictive model that varies a lot if we slightly perturb the dataset.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=["medium-code"]
# # Bagging: Bootstrap Aggregation
#
# The idea of *bagging* is to reduce model variance by averaging many models trained on random subsets of the data.
#
# ```python
# for i in range(n_models):
#     # collect data samples and fit models
#     X_i, y_i = sample_with_replacement(X, y, n_samples)
#     model = Model().fit(X_i, y_i)
#     ensemble.append(model)
#
# # output average prediction at test time:
# y_test = ensemble.average_prediction(x_test)
# ```
# The data samples are taken with replacement and known as bootstrap samples.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Bagged Polynomial Regression
#
# Let's apply bagging to our polynomial regression problem.
#
# We are going to train a large number of polynomial regressions on random subsets of the dataset of points that we created earlier.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# We start by training an ensemble of bagged models.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
n_models, n_subset = 10000, 30
ensemble, Xs, ys = [], [], []
for i in range(n_models):
    # take a random subset of the data
    random_idx = np.random.randint(0, 30, size=(n_subset,))
    X_random, y_random = X[random_idx], y[random_idx]

    # train a polynomial regression model
    polynomial_features = PolynomialFeatures(degree=6, include_bias=False)
    linear_regression = LinearRegression()
    pipeline = Pipeline([("pf", polynomial_features), ("lr", linear_regression)])
    pipeline.fit(X_random[:, np.newaxis], y_random)

    # add it to our set of bagged models
    ensemble += [pipeline]
    Xs += [X_random]
    ys += [y_random]

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Let's visualize the prediction of the bagged model on each random dataset sample and compare to predictions from an un-bagged models.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
n_plots, X_line = 3, np.linspace(0, 1, 25)
plt.figure(figsize=(14, 5))
for i in range(n_plots):
    ax = plt.subplot(1, n_plots, i + 1)

    # generate average predictions
    y_lines = np.zeros((25, n_models))
    for j, model in enumerate(ensemble):
        y_lines[:, j] = model.predict(X_line[:, np.newaxis])
    y_line = y_lines.mean(axis=1)

    # visualize them
    ax.plot(X_line, true_fn(X_line), label="True function")
    ax.plot(X_line, y_lines[:, i], label="Model Trained on Samples")
    ax.plot(X_line, y_line, label="Bagged Model")
    ax.scatter(Xs[i], ys[i], edgecolor="b", s=20, label="Samples", alpha=0.2)
    ax.set_xlim((0, 1))
    ax.set_ylim((-2, 2))
    ax.legend(loc="best")
    ax.set_title("Random sample %d" % i)

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Extensions of Bagging
#
# There exist a few closely related techniques to bagging.
# * Pasting is when samples are taken without replacement.
# * Random features are when we randomly sample the features.
# * Random patching is when we do both of the above.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Summary: Part 1
#
# * **High-variance models:** Overfit training data and vary significantly with small dataset changes
# * **Bootstrap aggregation (bagging):** Reduces variance by averaging predictions from models trained on random data subsets
# * **Bootstrap samples:** Random samples taken with replacement from the original dataset
# * **Practical application:** Demonstrated bagging on polynomial regression, showing smoother and more stable predictions
# * **Related techniques:** Pasting (without replacement), random features, and random patching

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# <left><img width=25% src="img/cu_logo.svg"></left>
# # Part 2: Random Forests
#
# Next, let's see how bagging can be applied to decision trees. This will also provide us with a new algorithm.
#

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=["medium-code"]
# # Review: Bagging
#
# The idea of *bagging* is to reduce model variance by averaging many models trained on random subsets of the data.
#
# ```python
# for i in range(n_models):
#     # collect data samples and fit models
#     X_i, y_i = sample_with_replacement(X, y, n_samples)
#     model = Model().fit(X_i, y_i)
#     ensemble.append(model)
#
# # output average prediction at test time:
# y_test = ensemble.average_prediction(x_test)
# ```
# The data samples are taken with replacement and known as bootstrap samples.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Review: Decision Trees
#
# A decision tree is a model $f : \mathcal{X} \to \mathcal{Y}$ of the form
# $$ f(x) = \sum_{R \in \mathcal{R}} y_R \mathbb{I}\{x \in R\}. $$
# * The $\mathbb{I}\{\cdot\}$ is an indicator function (one if $\{\cdot\}$ is true, else zero) and values $y_R \in \mathcal{Y}$ are the outputs for that region.
# * The set $\mathcal{R}$ is a collection of decision regions. They are obtained by *recursive binary splitting*.
# * The rules defining the regions $\mathcal{R}$ can be organized into a tree, with one rule per internal node and regions being the leaves.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# We can also illustrate decision trees via this figure from [Hastie et al.](https://hastie.su.domains/MOOC-Slides/trees.pdf)
#
# <left><img width=50% src="img/decision_tree.png"></left>

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Classification Dataset: Iris Flowers
#
# Let's now look at the performance of decision trees on the Iris flowers.

# %% editable=true slideshow={"slide_type": "skip"} tags=[]
import numpy as np
import pandas as pd
from sklearn import datasets

# Load the Iris dataset
iris = datasets.load_iris(as_frame=True)

# %% editable=true slideshow={"slide_type": "skip"} tags=[]
# print part of the dataset
iris_X, iris_y = iris.data, iris.target
pd.concat([iris_X, iris_y], axis=1).head()

# %% editable=true slideshow={"slide_type": "subslide"} tags=[]
# Plot also the training points
p1 = plt.scatter(
    iris_X.iloc[:, 0], iris_X.iloc[:, 1], c=iris_y, s=50, cmap=plt.cm.Paired
)
plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")
plt.legend(
    handles=p1.legend_elements()[0],
    labels=["Setosa", "Versicolour", "Virginica"],
    loc="lower right",
)

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Decision Trees on the Flower Dataset
#
# Let's now consider what happens when we train a decision tree on the Iris flower dataset.

# %% editable=true slideshow={"slide_type": "skip"} tags=[]
# https://scikit-learn.org/stable/auto_examples/neighbors/plot_classification.html
import warnings

from matplotlib.colors import ListedColormap
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")


def make_grid(X):
    # Plot the decision boundary. For that, we will assign a color to each
    # point in the mesh [x_min, x_max]x[y_min, y_max].
    x_min, x_max = X.iloc[:, 0].min() - 0.1, X.iloc[:, 0].max() + 0.1
    y_min, y_max = X.iloc[:, 1].min() - 0.1, X.iloc[:, 1].max() + 0.1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02), np.arange(y_min, y_max, 0.02))
    return xx, yy, x_min, x_max, y_min, y_max


def make_2d_preds(clf, X):
    xx, yy, x_min, x_max, y_min, y_max = make_grid(X)
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    return Z


def make_2d_plot(ax, Z, X, y):
    # Create color maps
    cmap_light = ListedColormap(["orange", "cyan", "cornflowerblue"])
    cmap_bold = ListedColormap(["darkorange", "c", "darkblue"])

    xx, yy, x_min, x_max, y_min, y_max = make_grid(X)

    # Put the result into a color plot
    ax.pcolormesh(xx, yy, Z, cmap=plt.cm.Paired)

    # Plot also the training points
    ax.scatter(X.iloc[:, 0], X.iloc[:, 1], c=y, cmap=plt.cm.Paired, edgecolor="k", s=50)
    ax.set_xlabel("Sepal Length")
    ax.set_ylabel("Sepal Width")
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())


# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
# Train a Decision Tree Model
ax = plt.gca()
X = iris_X.iloc[:, :2]
clf = DecisionTreeClassifier()
clf.fit(X, iris_y)
Z = make_2d_preds(clf, X)
make_2d_plot(ax, Z, X, iris_y)

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Two Problems With Decision Trees
#
# We see two problems with the output of the decision tree on the Iris dataset:
# * The decision boundary between the two classes is very non-smooth and blocky.
# * The decision tree overfits the data and the decision regions are highly fragmented.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # High-Variance Decision Trees
#
# When the trees have sufficiently high depth, they can quickly overfit the data.
#
# Recall that this is called the *high variance* problem, because small perturbations of the data lead to large changes in model predictions.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Consider the performance of a decision tree classifier on 3 random subsets of the data.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
n_plots, n_flowers, n_samples = 3, iris_X.shape[0], 40
plt.figure(figsize=(14, 5))
for i in range(n_plots):
    ax = plt.subplot(1, n_plots, i + 1)
    random_idx = np.random.randint(0, n_flowers, size=(n_samples,))
    X_random, y_random = iris_X.iloc[random_idx, :2], iris_y[random_idx]

    clf = DecisionTreeClassifier()
    clf.fit(X_random, y_random)
    Z = make_2d_preds(clf, X_random)
    make_2d_plot(ax, Z, X_random, y_random)
    ax.set_title("Random sample %d" % i)

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Random Forests
#
# In order to reduce the variance of the basic decision tree, we apply bagging -- the variance reduction technique that we have seen earlier.
#
# We refer to bagged decision trees as *Random Forests*.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=["medium-code"]
# Instantiating our definition of bagging with decision trees, we obtain the following pseudocode definition of random forests:
#
# ```python
# for i in range(n_models):
#     # collect data samples and fit models
#     X_i, y_i = sample_with_replacement(X, y, n_samples)
#     model = DecisionTree().fit(X_i, y_i)
#     random_forest.append(model)
#
# # output average prediction at test time:
# y_test = random_forest.average_prediction(x_test)
# ```

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# We may implement random forests in python as follows:

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
np.random.seed(1000)
n_models, n_flowers, n_subset = 300, iris_X.shape[0], 10
random_forest = []
for i in range(n_models):
    # sample the data with replacement
    random_idx = np.random.randint(0, n_flowers, size=(n_subset,))
    X_random, y_random = iris_X.iloc[random_idx, :2], iris_y[random_idx]

    # train a decision tree model
    clf = DecisionTreeClassifier()
    clf.fit(X_random, y_random)

    # append it to our ensemble
    random_forest += [clf]

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Random Forests on the Flower Dataset
#
# Consider now what happens when we deploy random forests on the same dataset as before.
#
# Now, each prediction is the average on the set of bagged decision trees.

# %% editable=true slideshow={"slide_type": "subslide"} tags=[]
# Visualize predictions from a random forest
ax = plt.gca()

# compute average predictions from all the models in the ensemble
X_all, y_all = iris_X.iloc[:, :2], iris_y
Z_list = []
for clf in random_forest:
    Z_clf = make_2d_preds(clf, X_all)
    Z_list += [Z_clf]
Z_avg = np.stack(Z_list, axis=2).mean(axis=2)

# visualize predictions
make_2d_plot(ax, np.rint(Z_avg), X_all, y_all)

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# The boundaries are much more smooth and well-behaved.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Algorithm: Random Forests
#
# * __Type__: Supervised learning (regression and classification).
# * __Model family__: Bagged decision trees.
# * __Objective function__: Squared error, misclassification error, Gini index, etc.
# * __Optimizer__: Greedy addition of rules, followed by pruning.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Pros and Cons of Random Forests
#
# Random forests remain a popular machine learning algorithm:
# * They require little data preparation (no rescaling, handle continuous and discrete features, work well for classification and regression).
# * They are often quite accurate.
#
# Their main disadvantages are that:
# * They are not interpretable.
# * They do not work with unstructured data (images, audio).

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Summary: Part 2
#
# * **Random forests:** Bagging applied to decision trees to reduce variance and overfitting
# * **Decision tree limitations:** Blocky boundaries, fragmented regions, and high variance with small data changes
# * **Ensemble averaging:** Combines predictions from many trees trained on bootstrap samples for smoother boundaries
# * **Implementation:** Train multiple decision trees on random subsets, average their predictions
# * **Practical advantages:** Little data preparation needed, handle mixed feature types, often highly accurate
# * **Trade-offs:** Loss of interpretability and not suitable for unstructured data

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# <left><img width=25% src="img/cu_logo.svg"></left>
# # Part 3: Boosting
#
# We are now going to see a different way of combining models called *boosting*.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Review: Overfitting
#
# Overfitting is one of the most common failure modes of machine learning.
# * An expressive model (e.g., polynomial) fits training data perfectly.
# * But it makes incorrect test set predictions, and doesn't generalize.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=["medium-code"]
# # Review: Bagging
#
# *Bagging* reduces *overfitting* by averaging many expressive models.
#
# ```python
# for i in range(n_models):
#     # collect data samples and fit models
#     X_i, y_i = sample_with_replacement(X, y, n_samples)
#     model = Model().fit(X_i, y_i)
#     ensemble.append(model)
#
# # output average prediction at test time:
# y_test = ensemble.average_prediction(x_test)
# ```
# <!-- Data samples taken with replacement are known as bootstrap samples. -->

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Review: Underfitting
#
# Underfitting is another common problem in machine learning.
# * The model is too simple to fit the data well.
# * Training performance is low, hence test performance is low.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Boosting
#
# The idea of *boosting* is to reduce *underfitting* by combining models that correct each others' errors.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * As in bagging, we combine many models $g_t$ into one *ensemble* $f$.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * Unlike bagging, the $g_t$ are __small__ and tend to __underfit__.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * Each $g_t$ fits the points where the previous models made errors.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Weak Learners
#
# A key ingredient of a boosting algorithm is a *weak learner*.
#
# * Intuitively, this is a model that is slightly better than random.
# * Examples of weak learners include: small linear models, small decision trees.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Structure of a Boosting Algorithm
#
# Boosting reduces *underfitting* via models that correct each others' errors.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# 1. Compute weights $w^{(i)}$ for each $i$ based on $t$-th model predictions $f_t(x^{(i)})$ and targets $y^{(i)}$. Give more weight to points with errors.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# 2. Fit new weak learner $g_t$ on $\mathcal{D} = \{(x^{(i)}, y^{(i)})\}$ with weights $w^{(i)}$.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# 3. Set $f_{t+1} = f_t + \alpha_t g_t$ for some weight $\alpha_t$. Go to Step 1 and repeat.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=["medium-code"]
# In Python-like pseudocode this looks as follows:
#
# ```python
# weights, ensemble = np.ones(n_data,), Ensemble([])
# for i in range(n_models):
#     model = SimpleBaseModel().fit(X, y, weights)
#     predictions = ensemble.predict(X)
#     model_weight, weights = update_weights(weights, predictions)
#     ensemble.add(model, model_weight)
#
# # output consensus prediction at test time:
# y_test = ensemble.predict(X_test)
# ```

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Origins of Boosting
#
# Boosting was initially developed in the 90s within theoretical ML.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * Boosting originally addressed a theoretical question: can weak learners (>50% accuracy) be combined into a strong learner?

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * This research led to a practical algorithm called *AdaBoost*.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# There are now many types of boosting algorithms.
# <!-- Today, there exist many algorithms that are considered types of boosting, even though they're not derived from the perspective of theoretical ML. -->

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Defining AdaBoost
#
# One of the first practical boosting algorithms was *AdaBoost*.
#
# We start with uniform $w^{(i)} = 1/n$ and $f = 0$. Then for $t=1,2,...,T$:

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# 1. Fit weak learner $g_t$ on $\mathcal{D}$ with weights $w^{(i)}$.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# 2. Compute misclassification error $e_t = \frac{\sum_{i=1}^n w^{(i)} \mathbb{I}\{y^{(i)} \neq f(x^{(i)})\}}{\sum_{i=1}^n w^{(i)}}$

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# 3. Compute model weight $\alpha_t = \log[(1-e_t)/e_t]$. Set $f \gets f + \alpha_t g_t$.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# 4. Compute new data weights $$w^{(i)} \gets w^{(i)}\exp[\alpha_t \mathbb{I}\{y^{(i)} \neq f(x^{(i)})\} ]$$

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # AdaBoost: An Example
#
# Let's implement AdaBoost on a simple dataset to see what it can do.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Let's start by creating a classification dataset.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
# https://scikit-learn.org/stable/auto_examples/ensemble/plot_adaboost_twoclass.html
from sklearn.datasets import make_gaussian_quantiles

# Construct dataset
X1, y1 = make_gaussian_quantiles(
    cov=2.0, n_samples=200, n_features=2, n_classes=2, random_state=1
)
X2, y2 = make_gaussian_quantiles(
    mean=(3, 3), cov=1.5, n_samples=300, n_features=2, n_classes=2, random_state=1
)
X = np.concatenate((X1, X2))
y = np.concatenate((y1, -y2 + 1))

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# We can visualize this dataset using `matplotlib`.

# %% editable=true slideshow={"slide_type": "subslide"} tags=[]
import matplotlib.pyplot as plt

plt.rcParams["figure.figsize"] = [12, 4]

plot_colors, plot_step, class_names = "br", 0.02, "AB"
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

for i, n, c in zip(range(2), class_names, plot_colors):
    idx = np.where(y == i)
    plt.scatter(
        X[idx, 0],
        X[idx, 1],
        s=60,
        edgecolor="k",
        label="Class %s" % n,
    )
plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)
plt.legend()

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Let's now train AdaBoost on this dataset.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

# Create and fit an AdaBoosted decision tree
bdt = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=200)
bdt.fit(X, y)

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# Visualizing the output of the algorithm, we see that it can learn a highly non-linear decision boundary to separate the two classes.

# %% editable=true slideshow={"slide_type": "subslide"} tags=[]
xx, yy = np.meshgrid(
    np.arange(x_min, x_max, plot_step), np.arange(y_min, y_max, plot_step)
)

# plot decision boundary
Z = bdt.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)
cs = plt.contourf(xx, yy, Z, cmap=plt.cm.Paired)

# plot training points
for i, n, c in zip(range(2), class_names, plot_colors):
    idx = np.where(y == i)
    plt.scatter(
        X[idx, 0],
        X[idx, 1],
        cmap=plt.cm.Paired,
        s=60,
        edgecolor="k",
        label="Class %s" % n,
    )
plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=[]
# # Algorithm: AdaBoost
#
# * __Type__: Supervised learning (classification).
# * __Model family__: Ensembles of weak learners (often decision trees).
# * __Objective function__: Exponential loss.
# * __Optimizer__: Forward stagewise additive model building.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Pros and Cons of Boosting
#
# Boosting algorithms generalize AdaBoost and offer many advantages:
# * High accuracy via a highly expressive non-linear model family.
# * Low pre-processing requirements if trees are used as weak learners.
#
# Disadvantages include:
# * Large ensembles can be expensive to train.
# * The interpretability of the weak learners is lost.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Ensembling
#
# Boosting and bagging are special cases of *ensembling*.
#
# The idea of ensembling is to combine many models into one.
# * Bagging is a form of ensembling to reduce overfitting
# * Boosting is a form of ensembling to reduce underfitting

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * In stacking, we train $m$ independent models $g_j(x)$ (possibly from different model classes) and then train another model $f(x)$ to predict $y$ from the outputs of the $g_j$.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Summary: bagging vs boosting
#
# <center>
# <img width=70% src="img/bagging_vs_boosting.jpeg"/><br/>
# <small><a href="https://medium.com/@roshmitadey/bagging-v-s-boosting-be765c970fd1#:~:text=Bagging%3A%20Aims%20to%20create%20diverse,the%20weaknesses%20of%20its%20predecessors.">Image source: Bagging v/s Boosting</a></small>
# </center>

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Summary: Part 3
#
# * **Boosting:** Reduces underfitting by combining weak learners that correct each other's errors
# * **Weak learners:** Simple models (e.g., shallow trees, linear models) slightly better than random
# * **Sequential training:** Each model focuses on points where previous models made errors
# * **AdaBoost:** First practical boosting algorithm using weighted training samples and exponential loss
# * **Model weighting:** Better performing weak learners receive higher weights in the ensemble
# * **Ensembling framework:** Both bagging (reduces overfitting) and boosting (reduces underfitting) combine multiple models

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# <left><img width=25% src="img/cu_logo.svg"></left>
# # Part 4: Gradient Boosting
#
# We are now, *very briefly*, going to see another way of applying boosting algorithms that is inspired by gradient descent.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Recall: Supervised Learning
#
# Recall that in regular supervised learning, we minimize an objective $J(\theta)$
# $$J(\theta) = \sum_{i=1}^n  L\left( y^{(i)}, f_\theta( x^{(i)}) \right)$$
# over a dataset, where $L$ is a loss and $f_\theta$ is a model with parameters $\theta$.
#

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# ### Recall: The Optimizer (Gradient Descent)
#
# The gradient $\nabla J(\theta)$ is the $d$-dimensional vector of partial derivatives:
#
# $$ \nabla J (\theta) = \begin{bmatrix}
# \frac{\partial J(\theta)}{\partial \theta_1} \\
# \frac{\partial J(\theta)}{\partial \theta_2} \\
# \vdots \\
# \frac{\partial J(\theta)}{\partial \theta_d}
# \end{bmatrix}.$$
#
# The $j$-th entry of the vector $\nabla J (\theta)$ is the partial derivative $\frac{\partial J(\theta)}{\partial \theta_j}$ of $J$ with respect to the $j$-th component of $\theta$.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# We can optimize $J(\theta)$ using gradient descent via the usual update rule:
# $$\theta_t \gets \theta_{t-1} - \alpha_t \nabla J(\theta_{t-1}).$$

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Functional Optimization
#
# Instead of optimizing $J(\theta)$, let's directly optimize $J(f)$ over *functions* $f$!

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# This requires a few simplifying assumptions (for now):

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * The set $\mathcal{X}=\{x_1, ..., x_m\}$ of possible $x$ is finite and has size $m$.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * Thus, each $f(x)$ is a finite dimensional vector of size $m$.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# In other words, we can view $f : \mathcal{X} \to \mathcal{Y}$ over a finite $\mathcal{X}$ as a vector in $\mathbb{R}^m$:
#
# $$ f = \begin{bmatrix}
# f_1 \\
# f_2 \\
# \vdots \\
# f_m
# \end{bmatrix}
# = \begin{bmatrix}
# f(x_1) \\
# f(x_2) \\
# \vdots \\
# f(x_m)
# \end{bmatrix}.$$
#
# $f$ is an $m$-dimensional vector; its $j$-th component is the prediction $f(x_j)$.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Supervised Learning Over Functions
#
# Now, supervised learning becomes a functional optimization problem over
# $$J(f) = \sum_{i=1}^n  L\left( y^{(i)}, f( x^{(i)}) \right)$$
# where $f \in \mathbb{R}^m$ is a vector, and $L$ is a loss over a dataset $\{x^{(i)}, y^{(i)}\}_{i=1}^n$.
#

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# We can think of this as setting the parameters $\theta$ directly to values of $f$.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Functional Gradients
#
# How do we optimize $J(f)$ over $f$? 

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# $f$ is a finite-dimensional vector; thus we use the *functional gradient* of $J$:
#
# $$ \nabla J(f)= \begin{bmatrix}
# \frac{d J}{d f_1} \\
# \frac{d J}{d f_2} \\
# \vdots \\
# \frac{d J}{d f_m} \\
# \end{bmatrix}
# = \begin{bmatrix}
# \frac{d J}{d f(x_1)} \\
# \frac{d J}{d f(x_2)} \\
# \vdots \\
# \frac{d J}{d f(x_m)} \\
# \end{bmatrix}
# $$
#
# This is very similar to taking the gradient with respect to parameters $\theta$.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Let's further compare the parametric and the functional gradients.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * $\nabla J(\theta_0)$ tells how to modify $\theta_0$ to decrease $J$ at $J(\theta_0)$.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * $\nabla J(f_0)$ tells how to modify $f_0$ to decrease $J$ at $J(f_0)$.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# # Functional Gradient Descent
#
# How do we optimize the functional supervised learning objective?
# $$J(f) = \sum_{i=1}^n  L\left( y^{(i)}, f( x^{(i)}) \right)$$

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# We perform gradient descent over $f$:
# $$f_t \gets f_{t-1} - \alpha_t \nabla J(f_{t-1}).$$

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# This is analogous to regular gradient descent:
# $$\theta_t \gets \theta_{t-1} - \alpha_t \nabla J(\theta_{t-1}).$$

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# This is best understood via a picture.
#
# <center><img width=100% src="img/functional_gradient.png"></center>

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# After $T$ steps of $f_t \gets f_{t-1} - \alpha_t \nabla J(f_{t-1})$, we get a model of the form
# $$f_T = \sum_{t=0}^{T-1} \alpha_t \nabla J(f_{t})$$
#
# * Each $\nabla J(f_{t})$ is a function of $x$, thus so is $f_T$

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Problems With Functional Supervised Learning
#
# However, in its current form, this approach is not practical.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * Typically $m = |\mathcal{X}|$ is very large (even infinite). Thus, we cannot estimate $\nabla J(f)$ everywhere.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * Even if we could, the model $f$ would be too expressive and overfit.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Approximating Functional Gradients
#
# Our approach will be to estimate $\nabla J(f_t)$ from data using a model $g_t$.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# We will then perform approximate functional gradient descent using
#
# $$f_t \gets f_{t-1} - \alpha_t g_t$$
#
# which is approximately $f_t \gets f_{t-1} - \alpha_t \nabla J(f_{t-1}).$

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Estimating Functional Gradients From Data
#
# How do we approximate $\nabla J(f)$ using a parametric model $g_\phi$ with parameters $\phi$?

# %% [markdown] slideshow={"slide_type": "fragment"}
# * Recall: $\nabla J(f)$ is a vector. We can evaluate $\nabla J(f)(x_j)$ at any $x_j$.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * We also have a dataset $\mathcal{D} = \{x^{(i)}, y^{(i)} \mid i=1,...,n\}$.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# Let's use supervised learning to build a model $g_t(x) \approx \nabla J(f)(x)$ on $\mathcal{D}$.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# First, we need a formula for $\nabla J(f)(x^{(i)})$. Assume all $x^{(i)}$ are unique.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * Recall that we defined $J(f) = \sum_{i=1}^n  L\left( y^{(i)}, f( x^{(i)}) \right)$.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * Then we have that
# $$ \nabla J(f)(x^{(i)}) = \frac{d}{d f(x^{(i)})} J(f) = \frac{d}{d f(x^{(i)})} L( y^{(i)}, f(x^{(i)})).$$

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * For example, if $L$ is the $L_2$ loss, then $\nabla J(f)(x^{(i)}) = y^{(i)} - f(x^{(i)})$ (note that this is the *residual*)

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Fitting Functional Gradients
#
# In order to fit functional gradients, we apply supervised learning.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# 1. We compute $\nabla J(f)$ on the training dataset:
# $$\mathcal{D}_g = \left\{ \left(x^{(i)}, \nabla J(f)(x^{(i)}) \right), i=1,2,\ldots,n \right\} $$

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# 2. We train a model $g : \mathcal{X} \to \mathbb{R}$ on $\mathcal{D}_g$ to predict extrapolated functional gradients at any $x$:
# $$ g(x) \approx \nabla J(f)(x).$$

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# In simpler terms: in gradient boosting methods, we train new models on residuals.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Gradient Boosting
#
# Gradient boosting is functional gradient descent with estimated gradients.
#
# Start with $f(x) = 0$. Then, at each step $t>1$:

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# 1. Create a training dataset $\mathcal{D}_g$ and fit $g_t$ on $\mathcal{D}_g$ such that
# $$ g_t(x) \approx \nabla J(f)(x).$$

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# 2. Take a step of grad descent using approximate grads with step $\alpha_t$:
# $$f_t = f_{t-1} - \alpha_t \cdot g_t.$$

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Interpreting Gradient Boosting
#
# Notice how after $T$ steps we get an additive model of the form
# $$ f(x) = \sum_{t=1}^T \alpha_t g_t(x). $$
# This looks like the output of a boosting algorithm!

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * This works for any differentiable loss $L$.
# * It does not require any mathematical derivations for new $L$.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Losses for Gradient Boosting
#
# Gradient boosting can optimize a wide range of losses.
#
# 1. Regression losses:
#     * L2, L1, and Huber (L1/L2 interpolation) losses.
#     * Quantile loss: estimates quantiles of distribution of $p(y|x)$.
# 2. Classification losses:
#     * Log-loss, softmax loss, exponential loss, negative binomial likelihood, etc.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Practical Considerations
#
# When using gradient boosting these additional facts are useful:
# * We often use decision trees as $g_t$ for minimal input processing.
# * We can regularize via size of $g_t$, step size $\alpha$, and using *early stopping*.
# * We can scale-up gradient boosting to big data by subsampling data at each iteration (a form of *stochastic* gradient descent).

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Algorithm: Gradient Boosting
#
# * __Type__: Supervised learning (classification and regression).
# * __Model family__: Ensembles of weak learners (often decision trees).
# * __Objective function__: Any differentiable loss function.
# * __Optimizer__: Gradient descent in functional space. Weak learner uses its own optimizer.
# * __Probabilistic interpretation__: None in general; certain losses may have one.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Gradient Boosting: An Example
#
# Let's now try running Gradient Boosted Decision Trees on a small regression dataset.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# First we create the dataset.

# %% editable=true slideshow={"slide_type": "subslide"} tags=[]
# https://scikit-learn.org/stable/auto_examples/ensemble/plot_gradient_boosting_quantile.html
X = np.atleast_2d(np.random.uniform(0, 10.0, size=100)).T
X = X.astype(np.float32)
f = lambda x: x * np.sin(x)
y = f(X).ravel()
dy = 1.5 + 1.0 * np.random.random(y.shape)
y += np.random.normal(0, dy)

xx = np.atleast_2d(np.linspace(0, 10, 1000)).T
plt.plot(xx, f(xx), "g:", label=r"$f(x) = x\,\sin(x)$")
plt.plot(X, y, "b.", markersize=10, label="Observations")
plt.legend();

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Next, we train a GBDT regressor.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
from sklearn.ensemble import GradientBoostingRegressor

alpha = 0.95
clf = GradientBoostingRegressor(
    loss="squared_error",
    alpha=alpha,
    n_estimators=250,
    max_depth=3,
    learning_rate=0.1,
    min_samples_leaf=9,
    min_samples_split=9,
)
clf.fit(X, y)

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# We may now visualize its predictions

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
y_pred = clf.predict(xx)
plt.plot(xx, f(xx), "g:", label=r"$f(x) = x\,\sin(x)$")
plt.plot(X, y, "b.", markersize=10, label="Observations")
plt.plot(xx, y_pred, "r-", label="Prediction")

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Pros and Cons of Gradient Boosting
#
# Gradient boosted decision trees (GBTs) are one of the best off-the-shelf ML algorithms that exist, often on par with deep learning.
# * Attain state-of-the-art performance. GBTs rule on Kaggle.
# * Require little data pre-processing and tuning.
# * Work with any objective, including probabilistic ones.
#
# Their main limitations are:
# * GBTs don't work with unstructured data like images, audio.
# * Implementations not as flexible as modern neural net libraries.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Summary: Part 4
#
# * **Gradient boosting:** Functional gradient descent where weak learners approximate gradients of the loss function
# * **Iterative refinement:** Each step adds a model that approximates the negative gradient, reducing the loss
# * **Flexibility:** Works with any differentiable loss function (regression, classification, custom objectives)
# * **Decision trees as weak learners:** Minimal preprocessing needed, captures non-linear patterns effectively
# * **Regularization techniques:** Model size, learning rate (step size), and early stopping prevent overfitting
# * **State-of-the-art performance:** GBDTs compete with deep learning on structured/tabular data, dominate Kaggle competitions

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# <left><img width=25% src="img/cu_logo.svg"></left>
# # Part 5: Cluster Ensembles
#
# We will now explore how ensemble approaches can be applied to unsupervised learning problems, particularly in clustering.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Review: Unsupervised Learning
#
# We have a dataset *without* labels. Our goal is to learn something interesting about the structure of the data:
#
# * __Clusters of related datapoints__. For example, we might want to discover groups of similar customers from the logs of an e-commerce website.
# * __Embeddings and latent spaces__. Transform the data into another space for 1) visualization, or 2) better features.
# * __Outliers__, i.e., particularly unusual or interesting datapoints. For example, suspicious financial transactions.
# * __Denoised signals__. Recovering an image corrupted with white noise.
# * __Generation__. Unconditionally create new samples, e.g., images.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Review: Clustering
#
# Clustering is the problem of identifying distinct components in the data.
# <!-- * A cluster $C_k \subseteq \mathcal{X}$ can be thought of as a subset of the space $\mathcal{X}$. -->
# <!-- * Datapoints in a cluster are more similar to each other than to points in other clusters -->
# <center><img width=60% src="img/gda_example.png"></center>
# <!-- * Clusters are usually defined by their centers, and potentially by other shape parameters. -->
# Applications: customer segmentation, topic discovery, disease subtyping

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Review: Clustering is an ill-posed problem
#
# Clustering is an **ill-posed problem**: we could have multiple, different, and yet valid solutions.
#
# <center><img width=50% src="img/strehl-phd-fig21.png"></center>
#
# <p style="font-size: 0.5em;">Alexander Strehl. <em>Relationship-based Clustering and Cluster Ensembles for High-dimensional Data Mining</em>. 2002. PhD thesis.</p>

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Review: $K$-Means
#
# * The algorithm seeks to find $K$ hidden clusters in the data.
# <!-- * Each cluster is characterized by its centroid (its mean). -->
# * The clusters reveal interesting structure in the data.

# %% editable=true slideshow={"slide_type": "fragment"} tags=["medium-code"]
# fit K-Means with K=3
from sklearn import datasets

iris = datasets.load_iris()

from sklearn import cluster

model = cluster.KMeans(n_clusters=3, n_init="auto")
model.fit(iris.data[:, [0, 1]])

# display the clusters
plt.scatter(iris.data[:, 0], iris.data[:, 1], alpha=0.5)
plt.scatter(
    model.cluster_centers_[:, 0], model.cluster_centers_[:, 1], marker="D", c="r", s=100
)
plt.ylabel("Sepal width (cm)")
plt.xlabel("Sepal length (cm)")
plt.title("Dataset of Iris flowers")
plt.legend(["Datapoints", "Probability peaks"]);

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# These clusters correspond to the three types of flowers found in the dataset, which we obtain from the labels.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
p1 = plt.scatter(
    iris.data[:, 0], iris.data[:, 1], alpha=1, c=iris.target, cmap="Paired"
)
plt.scatter(
    model.cluster_centers_[:, 0], model.cluster_centers_[:, 1], marker="D", c="r", s=100
)
plt.ylabel("Sepal width (cm)")
plt.xlabel("Sepal length (cm)")
plt.title("Dataset of Iris flowers")
plt.legend(
    handles=p1.legend_elements()[0],
    labels=["Iris Setosa", "Iris Versicolour", "Iris Virginica"],
);

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Some problems with $K$-Means

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# $K$-Means has a number of limitations:
#
# * Clustering can get stuck in local minima.
# * Measuring clustering quality is hard and relies on heuristics.
# * Can only capture hyperspherical clusters.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Clustering: other considerations

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * Clustering is an ill-posed problem where we group "similar" data points.
# * There are many different clustering algorithms.
#   * Different assumption about data structure.
#   * Different algorithms and parameters produce different solutions.
#   * There is no single best method.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Cluster ensembles or consensus clustering
#
# > Combine a set of clustering partitions into a unique consensus solution.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Consensus clustering approach

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# <center><img width=75% src="img/consensus_clustering-sim_mat.png"></center>

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# <center><img width=75% src="img/consensus_clustering-norm.png"></center>

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Clustering on complex data

# %% editable=true slideshow={"slide_type": ""} tags=[]
from sklearn.datasets import make_circles

np.random.seed(0)
X, y = make_circles(n_samples=400, shuffle=False, factor=0.3, noise=0.03, random_state=0)

fig, ax = plt.subplots(figsize=(5, 5))
sns.scatterplot(x=X[:, 0], y=X[:, 1], hue=y, ax=ax)
plt.title("Dataset with two concentric circles");

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # $K$-Means on complex data

# %% editable=true slideshow={"slide_type": ""} tags=[]
from sklearn.cluster import KMeans

k = 2
part = KMeans(n_clusters=k).fit_predict(X)
fig, ax = plt.subplots(figsize=(5, 5))
sns.scatterplot(
    x=X[:, 0], y=X[:, 1], hue=part, palette="tab20", ax=ax
)
plt.title(f"K-means with k={k}");

# %% editable=true slideshow={"slide_type": "subslide"} tags=[]
k = 3
part = KMeans(n_clusters=k).fit_predict(X)
fig, ax = plt.subplots(figsize=(5, 5))
sns.scatterplot(
    x=X[:, 0], y=X[:, 1], hue=part, palette="tab20", ax=ax
)
plt.title(f"K-means with k={k}");

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Hierarchical clustering on complex data

# %% editable=true slideshow={"slide_type": ""} tags=["medium-code"]
from sklearn.cluster import AgglomerativeClustering

k = 2
part = AgglomerativeClustering(
    n_clusters=k,
    linkage="average",
).fit_predict(X)

fig, ax = plt.subplots(figsize=(5, 5))
sns.scatterplot(
    x=X[:, 0], y=X[:, 1], hue=part, palette="tab20", ax=ax
)
plt.title(f"Hierarchical clustering with k={k}");

# %% editable=true slideshow={"slide_type": "subslide"} tags=[]
k = 3
part = AgglomerativeClustering(
    n_clusters=k,
    linkage="average",
).fit_predict(X)

fig, ax = plt.subplots(figsize=(5, 5))
sns.scatterplot(
    x=X[:, 0], y=X[:, 1], hue=part, palette="tab20", ax=ax
)
plt.title(f"Hierarchical clustering with k={k}");

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Consensus clustering on complex data

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Step 1: build an ensemble of clustering solutions
ensemble = np.array([
    KMeans(n_clusters=k, init="random", n_init=1).fit_predict(X)
    for k in range(10, 20+1)
])

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
ensemble

# %% editable=true slideshow={"slide_type": "subslide"} tags=[]
# Step 2: compute the coassociation matrix from the ensemble
from scipy.spatial.distance import pdist, squareform

def get_ensemble_distance_matrix(ensemble):
    """
    Given an ensemble, it computes the coassociation matrix (a distance matrix
    for all objects using the ensemble information). For each object pair, the
    coassociation matrix contains the percentage of times the pair of objects
    was clustered together in the ensemble.

    Args:
        ensemble:
            A numpy array representing a set of clustering solutions on the same
            data. Each row is a clustering solution (partition) and columns are
            objects.

    Returns:
        A numpy array representing a square distance matrix for all objects
        (coassociation matrix).
    """

    return squareform(pdist(ensemble.T, lambda u, v: (u != v).sum() / len(u)))


# %% editable=true slideshow={"slide_type": "subslide"} tags=[]
# create the coassociation matrix
coassoc_matrix = get_ensemble_distance_matrix(ensemble)

coassoc_matrix.shape

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
coassoc_matrix[:5, :5]

# %% editable=true slideshow={"slide_type": "subslide"} tags=[]
# Step 3: Apply a consensus function, like an "Evidence accumulation" approach (i.e., hierarchical
# clustering on coassociation matrix built using weak k-means instances)
consensus_partition = AgglomerativeClustering(
    n_clusters=2,
    metric="precomputed",
    linkage="average",
).fit_predict(coassoc_matrix)

# %% editable=true slideshow={"slide_type": "subslide"} tags=[]
fig, ax = plt.subplots(figsize=(5, 5))
sns.scatterplot(
    x=X[:, 0], y=X[:, 1], hue=consensus_partition, palette="tab20", ax=ax
)
plt.title(f"Evidence accumulation approach with k={k}");

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Summary: Part 5
#
# * **Clustering challenges:** Ill-posed problem with multiple valid solutions, depends on algorithm and parameters
# * **K-Means limitations:** Gets stuck in local minima, assumes hyperspherical clusters, hard to evaluate quality
# * **Consensus clustering:** Combines multiple clustering partitions into a single robust solution
# * **Coassociation matrix approach:** Tracks co-occurrence of samples in the same cluster across multiple runs
# * **Graph-based aggregation:** Uses connected components on thresholded similarity matrix to find final clusters
# * **Improved robustness:** Ensemble approach handles complex data structures better than individual K-Means runs

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # **Hands-on**: Applying Ensemble Approaches
#
# * Open file `lecture08-Python-hands_on-empty.ipynb` and follow the instructions there.

# %% editable=true slideshow={"slide_type": "skip"} tags=[]
