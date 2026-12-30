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
# # Lecture 2, hands-on: Building a classifier
# *(CPBS 7602: Introduction to Big Data in the Biomedical Sciences)*
#
# By __Milton Pividori__<br>Department of Biomedical Informatics<br>University of Colorado Anschutz Medical Campus

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# # Goals
# * Identifying the components of a supervised learning problem.
# * Basic understanding of tree-based algorithms.
# * Basic overview of overfitting.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# # Review: Regression vs. Classification
#
# Consider a training dataset $\mathcal{D} = \{(x^{(1)}, y^{(1)}), (x^{(2)}, y^{(2)}), \ldots, (x^{(n)}, y^{(n)})\}$.
#
# We distinguish between supervised learning problems depending on the targets $y^{(i)}$:
#
# 1. **Regression**: The target space is continuous: $\mathcal{Y} \subseteq \mathbb{R}$.
# 2. **Classification**: The target space is discrete: $\mathcal{Y} = \{y_1, y_2, \ldots, y_K\}$. <br>
#    <span style='color: gray'>Each of the $K$ discrete values corresponds to a *class* that we want to predict</span>

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Binary Classification
#
# An important special case of classification is when the number of classes $K=2$.
#
# In this case, we have an instance of a *binary classification* problem.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# # The Dataset

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## An Example: Classifying Iris Flowers
#
# Our running example for classification problems will be the **iris flower dataset**.
#
# This is a classic dataset originally published by [R. A. Fisher](https://en.wikipedia.org/wiki/Ronald_Fisher) in 1936.
#
# ![iris.png](attachment:042146d5-9342-4fbe-90f9-8728c728f16c.png)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Let's import the dataset from `sklearn`.

# %% editable=true slideshow={"slide_type": "-"} tags=[]
import warnings

warnings.filterwarnings("ignore")
from sklearn import datasets

iris = datasets.load_iris(as_frame=True)

# %% editable=true slideshow={"slide_type": ""} tags=[]
iris_X, iris_y = iris.data, iris.target

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Exercise 1: Analyze the Dataset
#
# Look at the variables with the Iris flowers data above and answer the **questions** below.
#
# *Tip:* running `print(iris.DESCR)` will give you a description of the dataset.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Question 1

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# What is the value of $n$ for this dataset? What does $n$ represent?

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# _Answer_: add answer

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Question 2

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# What is the value of $d$? What is $d$?

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# _Answer_: add answer

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Question 3

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# 1. Which variable has the inputs? Which variable has the targets?
# 1. For $i=3$, answer:
#    1. What does $x^{(i)}$ look like?
#    2. And $y^{(i)}$?

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# _Answer_: add answer

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Question 4

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Given the type of the targets, what kind of supervised learning approach should we use?
# 1. Is this a binary classification problem?

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# _Answer_: add answer

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# # The Learning Algorithm

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Decision Trees

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### The UCI Diabetes Dataset
#
# To explain what a decision tree is, we are going to use the UCI diabetes dataset that we worked with before.
#
# Let's start by loading this dataset.

# %% editable=true slideshow={"slide_type": ""} tags=[]
# %matplotlib inline
import matplotlib.pyplot as plt

plt.rcParams["figure.figsize"] = [12, 4]
from sklearn import datasets

# Load the diabetes dataset
diabetes = datasets.load_diabetes(as_frame=True, scaled=False)
print(diabetes.DESCR)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# We can also look at the data directly.

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Load the diabetes dataset
diabetes_X, diabetes_y = diabetes.data, diabetes.target

# create a binary risk feature
diabetes_y_risk = diabetes_y.copy()
diabetes_y_risk[:] = 0
diabetes_y_risk[diabetes_y > 150] = 1

# Print part of the dataset
diabetes_X.head()

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Decision Trees: Intuition
#
# Decision trees are machine learning models that mimic how a human would approach this problem.
# 1. We start by picking a feature (e.g., age).
# 2. Then we *branch* on the feature based on its value (e.g., age > 65?).
# 3. We select and branch on one or more features (e.g., is it a man?).
# 4. Then we return an output that depends on all the features we've seen (e.g., a man over 65).

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Decision Trees: Example
#
# Let's first see an example with the diabetes dataset.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# We will train a decision tree using its implementation in `sklearn`.

# %% editable=true slideshow={"slide_type": ""} tags=[]
from sklearn.tree import DecisionTreeClassifier, plot_tree

# create and fit the model
clf = DecisionTreeClassifier(max_depth=2)
clf.fit(diabetes_X.iloc[:, :4], diabetes_y_risk)

# visualize the model
plot_tree(clf, feature_names=diabetes_X.columns[:4], impurity=False, filled=True)
print("")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Decision Rules
#
# Let's now define a decision tree a bit more formally.
# - A decision rule $r : \mathcal{X} \to \{\text{true}, \text{false}\}$ is a partition of the feature space into two disjoint regions, e.g.:
# $$ r(x) = \begin{cases}\text{true} & \text{if } x_\text{bmi} \leq 27.25 \\ \text{false} & \text{if } x_\text{bmi} > 27.25 \end{cases} $$
# - Normally, a rule applies to only one feature or attribute $x_j$ of $x$.
# - If $x_j$ is continuous, the rule normally separates inputs $x_j$ into disjoint intervals $(-\infty, c], (c, \infty)$.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Decision Trees: Definition
#
# A decision tree is a (usually binary) tree, where:
# - Each internal node $n$ corresponds to a rule $r_n$.
# - The $j$-th edge out of $n$ is associated with a rule value $v_j$, and we follow the $j$-th edge if $r_n(x)=v_j$.
# - Each leaf node $l$ contains a prediction $f(x)$.
# - Given input $x$, we start at the root, apply its rule, follow the edge that corresponds to the outcome, and repeat recursively.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Exercise 2: Implement a Decision Tree Classifier

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Now, let's train a Decision Tree on the Iris flowers dataset!
# **IMPORTANT**: use only the first two features: sepal length and sepal width.
#
# But first, let's visualize our data:

# %% editable=true slideshow={"slide_type": "subslide"} tags=[]
# Plot the training points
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

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Ok. Now, let's implement and train our Decision Tree classifier using the Iris flowers dataset.
# Remember to check the documentation of the [`DecisionTreeClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html).

# %% editable=true slideshow={"slide_type": ""} tags=[]
# add code

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# **Question:** Use your trained model to predict the same data used for training. How is it performing?
#
# *Tip:* You can compare the model prediction with the true labels using the [accuracy](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html#sklearn.metrics.accuracy_score), although [there are many metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics).

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Exercise 3: Understand Decision Boundaries

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Use the [`DecisionBoundaryDisplay`](https://scikit-learn.org/dev/modules/generated/sklearn.inspection.DecisionBoundaryDisplay.html) class from scikit-learn to analyze how the classifier you built performed.

# %% editable=true slideshow={"slide_type": ""} tags=[]
# add code

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# **Question:** Do you see a problem with the decision boundaries above? Avoid searching on the Internet and instead explain it with your own words.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# _Answer_: add answer

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Exercise 4: Understand Decision Rules

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Use the [`plot_tree`](https://scikit-learn.org/stable/modules/generated/sklearn.tree.plot_tree.html) function to visualize the tree of your classifier.

# %% editable=true slideshow={"slide_type": ""} tags=[]
# add code

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# **Question:** Can you match points from the decision boundary above to the tree visualized here? Mention an example.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# _Answer_: add answer

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Exercise 5: Properly split data into training and testing sets
#
# Go to lecture 01, where we trained an MLP Classifier on handwritten digits. There, we used the function `train_test_split` from sklearn to split the data into train and test sets. Take that code and apply it here with Decision Trees and the Iris dataset. Play with the input features (first two vs all of them, etc) and the `test_size` parameter of function `train_test_split`.
#
# **Questions**:
#
# 1. From the classifier perspective, what's the difference between a "training" and a "test" set?
# 1. What is the performance of your classifier on the test set? What happened?

# %% editable=true slideshow={"slide_type": ""} tags=[]
# add code

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Exercise 6: Analyze the Learning Algorithm
#
# Based on your code in Exercise 2, and using your own words, answer the following questions:
# - What is the type of the ML approach?
# - What is the model class?
# - What is the objective function? Can we change the objective function for this model class?
# - What is the optimizer?

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# _Answer_: add answer
