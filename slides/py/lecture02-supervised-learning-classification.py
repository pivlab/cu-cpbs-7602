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
# # Lecture 2: Supervised Learning, Classification
#
# __Milton Pividori__<br>Department of Biomedical Informatics<br>University of Colorado Anschutz Medical Campus

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Announcements
#
# * **Assignment 01** will be announced tomorrow, Tue, Nov 25.
# * **Journal club** on Wed, Nov 26:
#   * There is an announcement on Canvas.
#   * Modality: see Lecture 1's slides.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Questions/Answers
#
# * Everyone was able to create a conda environment and execute lecture 01's slides, right?

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * You can open the slide notebook and run the code while we advance.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Recall: Supervised Learning
#
# The most common approach to machine learning is supervised learning.
#
# <center><img width=70% src="img/tesla_data.png"/></center>
#
# 1. First, we collect a dataset of labeled training examples.
# 2. We train a model to output accurate predictions on this dataset.
# 3. When the model sees new, similar data, it will also be accurate.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Agenda
#
# ### Part 1: Example of a Supervised Machine Learning Problem
# - Building a simple linear model to predict diabetes risk
# - Making predictions on new data
#
# ### Part 2: The Dataset
# - Formal notation for datasets, features, and targets
# - Regression vs. classification problems
#
# ### Part 3: The Learning Algorithm
# - Model class, objective functions, and optimizers
# - Training and evaluating models
#
# ### Hands-on Exercise
# - Build and analyze a decision tree classifier on Iris flower data

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Part 1: An Example of a Supervised Machine Learning Problem
#
# Let’s start by examining a simple example of a supervised learning problem.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # A Recipe for Applying Supervised Learning
#
# To apply supervised learning, we define a dataset and a learning algorithm.
#
# $$ \text{Dataset} + \text{Learning Algorithm} \to \text{Predictive Model} $$
#
# The output is a predictive model that maps inputs to targets. For instance, it can predict targets on new inputs.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # A Supervised Learning Dataset
#
# Let’s start with a simple example of a supervised learning problem: predicting diabetes risk.
#
# We start with a dataset of diabetes patients.
# * __Input:__ For each patient, we have access to their BMI and an estimate of diabetes risk (from 0-400).
# * __Output:__ We are interested in understanding how BMI affects an individual's diabetes risk.

# %% editable=true slideshow={"slide_type": "subslide"} tags=["large-code"]
import numpy as np
import pandas as pd

pd.options.display.float_format = "{:,.2f}".format
from sklearn import datasets

# We will use the UCI Diabetes Dataset
# It's a toy dataset often used to demo ML algorithms.
diabetes_X, diabetes_y = datasets.load_diabetes(return_X_y=True, as_frame=True)

# Use only the BMI feature
diabetes_X = diabetes_X.loc[:, ["bmi"]]

# The BMI is zero-centered and standardized; we recenter it for ease of presentation
diabetes_X = diabetes_X * 30 + 25

# Collect 20 data points
diabetes_X_train = diabetes_X.iloc[-20:]
diabetes_y_train = diabetes_y.iloc[-20:]

# Display some of the data points
pd.concat([diabetes_X_train, diabetes_y_train], axis=1).head()

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# We can also visualize this two-dimensional dataset.

# %% editable=true slideshow={"slide_type": "fragment"} tags=["large-code"]
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.figsize": [8, 3], "figure.dpi": 125})

plt.scatter(diabetes_X_train, diabetes_y_train, color="black")
plt.xlabel("Body Mass Index (BMI)")
plt.ylabel("Diabetes Risk")

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # The Model Family
#
# Let's assume that risk is a linear function of BMI. In other words, for some unknown $\theta_0, \theta_1 \in \mathbb{R}$, we have
# $$ y = \theta_1 \cdot x + \theta_0, $$
# where $x$ is the BMI (also called the independent variable), and $y$ is the diabetes risk score (the dependent variable).
#
# The parameters $\theta_1, \theta_0$ are the slope and the intercept of the line that relates $x$ to $y$.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# We can visualize this for a few values of $\theta_0, \theta_1$.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
theta_list = [(1, 2), (2, 1), (1, 0), (0, 1)]
for theta0, theta1 in theta_list:
    x = np.arange(10)
    y = theta1 * x + theta0
    plt.plot(x, y, label=f"intercept={theta0}, slope={theta1}")
plt.xlabel("$x$ (BMI)")
plt.ylabel("$y$ (diabetes risk score)")
plt.legend()

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # A Supervised Learning Algorithm: The Optimizer
#
# Given our assumption that $x,y$ follow a linear relationship, the goal of a supervised learning algorithm is to find a good set of parameters consistent with the data.
#
# This is an optimization problem.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# Let's call the `sklearn.linear_model` library to find a $\theta_1, \theta_0$ that fit the data well.

# %% editable=true slideshow={"slide_type": "subslide"} tags=["large-code"]
from sklearn import linear_model
from sklearn.metrics import mean_squared_error

# Create linear regression object
regr = linear_model.LinearRegression()

# Train the model using the training sets
regr.fit(diabetes_X_train, diabetes_y_train.values)

# Make predictions on the training set
diabetes_y_train_pred_bmi_only = regr.predict(diabetes_X_train)

# The coefficients
print(f"Slope (theta1): {regr.coef_[0]:.2f}")
print(f"Intercept (theta0): {regr.intercept_:.2f}")

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # A Supervised Learning Model (over scalar data)
#
# The supervised learning algorithm gave us a pair of parameters $\theta_1^*, \theta_0^*$. These define the *predictive model* $f^*$, defined as
# $$ f(x) = \theta_1^* \cdot x + \theta_0^*, $$
# where again $x$ is the BMI, and $y$ is the diabetes risk score.

# %% [markdown] colab_type="text" editable=true id="k59_taGfnn6K" slideshow={"slide_type": "subslide"} tags=[]
# We can visualize the linear model that best fits our data.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
plt.xlabel("Body Mass Index (BMI)")
plt.ylabel("Diabetes Risk")
plt.scatter(diabetes_X_train, diabetes_y_train, label="Data")
label = rf"Model --- slope ($\theta_1$) is ${regr.coef_[0]:.2f}$, intercept ($\theta_0$) is ${regr.intercept_:.2f}$"
plt.plot(
    diabetes_X_train,
    diabetes_y_train_pred_bmi_only,
    color="black",
    linewidth=2,
    label=label,
)
plt.legend()

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Making New Predictions
#
# Given a new dataset of patients with a known BMI, we can use this model to estimate their diabetes risk.
#
# Given an $x_\text{new}$, we can produce the prediction $y_\text{new}$ as
# $$ y_\text{new} = f(x_\text{new}) = \theta_1^* \cdot x_\text{new} + \theta_0^*. $$

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Let's start by loading more data. We will load three new patients (shown in red below) that we haven't seen before.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
# Collect 3 data points
test_indices = [0, 4, 7]
diabetes_X_test = diabetes_X.iloc[test_indices]
diabetes_y_test = diabetes_y.iloc[test_indices]

plt.scatter(diabetes_X_train, diabetes_y_train)
plt.scatter(diabetes_X_test, diabetes_y_test, color="red")
plt.xlabel("Body Mass Index (BMI)")
plt.ylabel("Diabetes Risk")
plt.legend(["Initial patients (training data)", "New patients (test data)"])

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Our linear model provides an estimate of the diabetes risk for these patients.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
# Generate predictions on the new patients
diabetes_y_test_pred_bmi_only = regr.predict(diabetes_X_test)

# Visualize the results
plt.xlabel("Body Mass Index (BMI)")
plt.ylabel("Diabetes Risk")
plt.scatter(diabetes_X_train, diabetes_y_train)
plt.scatter(diabetes_X_test, diabetes_y_test, color="red", marker="o")
plt.plot(diabetes_X_train, diabetes_y_train_pred_bmi_only, color="black", linewidth=1)
plt.plot(
    diabetes_X_test,
    diabetes_y_test_pred_bmi_only,
    "x",
    color="red",
    mew=3,
    markersize=8,
)
plt.legend(
    [
        "Initial patients (training data)",
        "New patients (test data)",
        "Trained linear model",
        "Model predictions on test data",
    ]
)

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Applications of Supervised Learning
#
# Many of the most important applications of machine learning are supervised:
# * Classifying medical images.
# * Translating between pairs of languages.
# * Detecting objects in a self-driving car.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# <left><img width=25% src="img/cu_logo.svg"></left>
# # Part 2: Anatomy of a Supervised Learning Problem: The Dataset
#
# We have seen an example of supervised machine learning for making predictions
# from a scalar value (the BMI).
#
# Let's now examine more closely the components of a supervised learning problem, starting with the dataset.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Recall: Three Components of a Supervised Machine Learning Problem
#
# To apply supervised learning, we define a dataset and a learning algorithm.
#
# $$ \text{Dataset} + \text{Learning Algorithm} \to \text{Predictive Model} $$
#
# The output is a predictive model that maps inputs to targets. For instance, it can predict targets on new inputs.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # A Supervised Learning Dataset
#
# Let's dive deeper into what a supervised learning dataset is.
#
# We will again use the UCI Diabetes Dataset as our example.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# The UCI dataset contains many additional data columns besides `bmi`, including age, sex, and blood pressure. We can ask `sklearn` to give us more information about this dataset.

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Load the diabetes dataset
diabetes = datasets.load_diabetes(as_frame=True)
print(diabetes.DESCR)

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # A Supervised Learning Dataset: Notation
#
# We say that a training dataset of size $n$ (e.g., $n$ patients) is a set
# $$\mathcal{D} = \{(x^{(i)}, y^{(i)}) \mid i = 1,2,...,n\}$$
#
# Each $x^{(i)}$ denotes an input (e.g., the measurements for patient $i$), and each $y^{(i)} \in \mathcal{Y}$ is a target (e.g., the diabetes risk).
#
# Together, $(x^{(i)}, y^{(i)})$ form a *training example*.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# We can look at the diabetes dataset in this form.

# %% editable=true slideshow={"slide_type": "fragment"} tags=["large-code"]
# Load the diabetes dataset
diabetes_X, diabetes_y = diabetes.data, diabetes.target

# Print part of the dataset
diabetes_X.head()

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Training Dataset: Inputs
#
# More precisely, an input $x^{(i)} \in \mathcal{X}$ is a $d$-dimensional vector of the form
# $$ x^{(i)} = \begin{bmatrix}
# x^{(i)}_1 \\
# x^{(i)}_2 \\
# \vdots \\
# x^{(i)}_d
# \end{bmatrix}$$
# For example, it could be the values of the $d$ features for patient $i$.
#
# The set $\mathcal{X}$ is called the feature space. Often, we have, $\mathcal{X} = \mathbb{R}^d$.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Let's look at data for one patient.

# %% editable=true slideshow={"slide_type": "fragment"} tags=["large-code"]
diabetes_X.iloc[0]

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Training Dataset: Features
#
# We refer to the numerical variables describing the patient as *features*. Examples of features include:
# * The age of a patient.
# * The patient's gender.
# * The patient's BMI.
#
# Note that these features in the above example have been mean-centered at zero and re-scaled to have a variance of one.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Training Dataset: Features
#
# Often, an input object has many attributes, and we want to use these features to define more complex descriptions of the input.
#
# * Is the patient old and a man? (Useful if old men are at risk).
# * Is the BMI above the obesity threshold?

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Let's create an "old man" feature.

# %% editable=true slideshow={"slide_type": "fragment"} tags=["large-code"]
diabetes_X["old_man"] = (diabetes_X["sex"] > 0) & (diabetes_X["age"] > 0.05)
diabetes_X.head()

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Training Dataset: Targets
#
# For each patient, we are interested in predicting a quantity of interest, the *target*. In our example, this is the patient's diabetes risk.
#
# Formally, when $(x^{(i)}, y^{(i)})$ form a *training example*, each $y^{(i)} \in \mathcal{Y}$ is a target. We call $\mathcal{Y}$ the target space.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# We plot the distribution of risk scores below.

# %% editable=true slideshow={"slide_type": "fragment"} tags=["large-code"]
plt.xlabel("Diabetes risk score")
plt.ylabel("Number of patients")
diabetes_y.hist()

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Targets: Regression vs. Classification
#
# We distinguish between two broad types of supervised learning problems that differ in the form of the target variable.
#
# Consider a training dataset $\mathcal{D} = \{(x^{(1)}, y^{(1)}), (x^{(2)}, y^{(2)}), \ldots, (x^{(n)}, y^{(n)})\}$.
#
# We distinguish between supervised learning problems depending on the targets $y^{(i)}$:
#
# 1. __Regression__: The target space is continuous: $\mathcal{Y} \subseteq \mathbb{R}$.
# 2. __Classification__: The target space is discrete: $\mathcal{Y} = \{y_1, y_2, \ldots y_K\}$. <br>
#    <span style='color: gray'>Each of the $K$ discrete values corresponds to a *class* that we want to predict</span>

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# <left><img width=25% src="img/cu_logo.svg"></left>
# # Part 3: Anatomy of a Supervised Learning Problem: The Learning Algorithm
#
# Let's now look at what a general supervised learning algorithm looks like.

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=[]
# # Recall: Three Components of a Supervised Machine Learning Problem
#
# To apply supervised learning, we define a dataset and a learning algorithm.
#
# $$ \text{Dataset} + \text{Learning Algorithm} \to \text{Predictive Model} $$
#
# The output is a predictive model that maps inputs to targets. For instance, it can predict targets on new inputs.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # The Components of a Supervised Machine Learning Algorithm
#
# We can also define the high-level structure of a supervised learning algorithm as consisting of three components:
# * A __model class__: the set of possible models we consider.
# * An __objective__ function, which defines how good a model is.
# * An __optimizer__, which finds the best predictive model in the model class according to the objective function.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Let's look again at our diabetes dataset for an example.

# %% editable=true slideshow={"slide_type": "fragment"} tags=["large-code"]
# Load the diabetes dataset
diabetes = datasets.load_diabetes(as_frame=True)
diabetes_X, diabetes_y = diabetes.data, diabetes.target

# Print part of the dataset
diabetes_X.head()

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=[]
# # Model: Notation
#
# For a data point $x_i$, we often assume the targets are generated by a
# ground-truth function and potentially corrupted.
# That is, $y_i=f^\star(x_i)+{\rm noise}$.
# We only observe the data and do not know the true function, and
# hence seek to approximately model $f^\star$ by searching a family of models.
#
# We'll say that a model is a function
# $$ f : \mathcal{X} \to \mathcal{Y} $$
# that maps inputs $x \in \mathcal{X}$ to targets $y \in \mathcal{Y}$.
#

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=[]
# Often, models have *parameters* $\theta \in \Theta$ living in a set $\Theta$. We will then write the model as
# $$ f_\theta : \mathcal{X} \to \mathcal{Y} $$
# to denote that it's parametrized by $\theta$.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Model Class: Notation
#
# Formally, the model <span style='color: grey'>(or <em>hypothesis</em>)</span> class is a set
# $$\mathcal{M} \subseteq \{f \mid f : \mathcal{X} \to \mathcal{Y} \}$$
# of possible models that map input features to targets.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# When the models $f_\theta$ are parametrized by *parameters* $\theta \in \Theta$ living in some set $\Theta$, we can also write
# $$\mathcal{M} = \{f_\theta \mid \theta \in \Theta \}.$$

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Model Class: Example with vector-valued features
#
# One simple approach is to assume that $x$ and $y$ are related by a linear model of the form
# \begin{align*}
# f(x) & = \theta_0 + \theta_1 \cdot x_1 + \theta_2 \cdot x_2 + ... + \theta_d \cdot x_d
# \end{align*}
# where $x$ is a featurized input and $y$ is the target.
#
# The $\theta_j$ are the *parameters* of the model, $\Theta = \mathbb{R}^{d+1}$, and $\mathcal{M} = \{ \theta_0 + \theta_1 \cdot x_1 + \theta_2 \cdot x_2 + ... + \theta_d \cdot x_d \mid \theta \in \mathbb{R}^{d+1} \}$
# <!-- By using the notation $x_0 = 1$, we can represent the model in a vectorized form
# $$ y = \sum_{j=0}^d \beta_j \cdot x_j = \vec \beta \cdot \vec x. $$
# where $\vec x$ is a vector of features. -->

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Objectives: Notation
#
# <!-- Given a training set, how do we pick the parameters $\theta$ for the model? A natural approach is to select $\theta$ such that $f_\theta(x^{(i)})$ is close to $y^{(i)}$ on a training dataset $\mathcal{D} = \{(x^{(i)}, y^{(i)}) \mid i = 1,2,...,n\}$. -->
#
# To capture this intuition, we define an *objective function* (also called a *loss function*)
# $$J(f) : \mathcal{M} \to [0, \infty), $$
# which describes the extent to which $f$ "fits" the data $\mathcal{D} = \{(x^{(i)}, y^{(i)}) \mid i = 1,2,...,n\}$.

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=[]
# When $f$ is parametrized by $\theta \in \Theta$, the objective becomes a function $J(\theta) : \Theta \to [0, \infty).$
#
#  <span style="color:grey;">Error-based objective functions for regression are typically lower-bounded by 0, but in general may take any real value (e.g., for classification)</span>

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Objective: Examples
#
# What would be some possible objective functions? We will see many, but here are a few examples:
# * Mean squared error: $$J(\theta) = \frac{1}{n} \sum_{i=1}^n \left( f_\theta(x^{(i)}) - y^{(i)} \right)^2$$
# * Absolute (L1) error: $$J(\theta) = \frac{1}{n} \sum_{i=1}^n \left| f_\theta(x^{(i)}) - y^{(i)} \right|$$
#
# These are defined for a dataset $\mathcal{D} = \{(x^{(i)}, y^{(i)}) \mid i = 1,2,...,n\}$.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Optimizer: Notation
#
# At a high level, an optimizer takes an objective $J$ and a model class $\mathcal{M}$ and finds a model $f \in \mathcal{M}$ with the smallest value of the objective $J$.
#
# \begin{align*}
# \min_{f \in \mathcal{M}} J(f)
# \end{align*}
#
# Intuitively, this is the function that best "fits" the data on the training dataset.

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=[]
# When $f$ is parametrized by $\theta \in \Theta$, the optimizer minimizes a function $J(\theta)$ over all $\theta \in \Theta$.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Optimizer: Example
#
# Behind the scenes, the `sklearn.linear_model.LinearRegression` algorithm optimizes the MSE loss.
# When $\mathcal{X}=\mathbb{R}$, $\Theta=\mathbb{R}^2$ for the intercept and slope terms.
#
# \begin{align*}
# \min_{\theta \in \mathbb{R}^2} \frac{1}{n} \sum_{i=1}^n \left( f_\theta(x^{(i)}) - y^{(i)} \right)^2
# \end{align*}
#
# We can easily measure the quality of the fit on the training set and the test set.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Let's use `sklearn` to fit a linear model with the MSE loss to our diabetes dataset, which now takes multi-dimensional features instead of just the scalar-valued BMI.

# %% editable=true slideshow={"slide_type": "fragment"} tags=["large-code"]
# Collect 20 data points for training
diabetes_X_train = diabetes_X.iloc[-20:]
diabetes_y_train = diabetes_y.iloc[-20:]

# Create linear regression object
regr = linear_model.LinearRegression()

# Train the model using the training sets
regr.fit(diabetes_X_train, diabetes_y_train.values)

# Make predictions on the training set
diabetes_y_train_pred = regr.predict(diabetes_X_train)

# Collect 3 data points for testing
diabetes_X_test = diabetes_X.iloc[test_indices]
diabetes_y_test = diabetes_y.iloc[test_indices]

# generate predictions on the new patients
diabetes_y_test_pred = regr.predict(diabetes_X_test)

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# Let's visualize the predictions on the same data and compare to the model only trained on the BMI features.

# %% editable=true slideshow={"slide_type": "fragment"} tags=["small-code"]
# Generate predictions on the new patients
diabetes_y_test_pred = regr.predict(diabetes_X_test)

# Visualize the results
plt.xlabel("Body Mass Index (BMI)")
plt.ylabel("Diabetes Risk")
l = plt.scatter(diabetes_X_train.loc[:, ["bmi"]], diabetes_y_train)  # noqa E741
plt.scatter(diabetes_X_test.loc[:, ["bmi"]], diabetes_y_test, color="red", marker="o")
plt.plot(
    diabetes_X_test.loc[:, ["bmi"]],
    diabetes_y_test_pred,
    "x",
    color="red",
    mew=3,
    markersize=8,
)
plt.plot(
    diabetes_X_test.loc[:, ["bmi"]],
    diabetes_y_test_pred_bmi_only,
    "x",
    color="purple",
    mew=3,
    markersize=8,
)
plt.legend(
    [
        "Initial patients (training data)",
        "New patients (unseen test data)",
        "Model predictions on test data (features: all)",
        "Model predictions on test data (features: only BMI)",
    ]
)

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Evaluating the Learned Models

# %% editable=true slideshow={"slide_type": "fragment"} tags=["large-code"]
# Calculate mean squared errors
train_mse_all = mean_squared_error(diabetes_y_train, diabetes_y_train_pred)
train_mse_bmi = mean_squared_error(diabetes_y_train, diabetes_y_train_pred_bmi_only)
test_mse_all = mean_squared_error(diabetes_y_test, diabetes_y_test_pred)
test_mse_bmi = mean_squared_error(diabetes_y_test, diabetes_y_test_pred_bmi_only)
test_mse_random = mean_squared_error(
    diabetes_y_test, np.random.randn(*diabetes_y_test_pred.shape)
)

# Print results with formatted output
print(f"Training set Mean Squared Error (all features): {train_mse_all:.2f}")
print(f"Training set Mean Squared Error (BMI only): {train_mse_bmi:.2f}")
print("-" * 80)
print(f"Test set Mean Squared Error (all features): {test_mse_all:.2f}")
print(f"Test set Mean Squared Error (BMI only): {test_mse_bmi:.2f}")
print("-" * 80)
print(f"Test set Mean Squared Error (random inputs): {test_mse_random:.2f}")

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# We lastly look at the MSE of the models we have fit in this lecture on the training and test datasets.
# Some trends:
#
# 1. The train MSE is lower than the test MSE.
# 2. The model using all the features outperforms the model predicting only from the BMI.
# 3. Both models are better than random noise.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Summary: Components of a Supervised Machine Learning Problem
#
# To apply supervised learning, we define a dataset and a learning algorithm.
#
# $$ \underbrace{\text{Dataset}}_\text{Features + Targets} + \underbrace{\text{Learning Algorithm}}_\text{Model Class + Objective + Optimizer } \to \text{Predictive Model} $$
#
# The output is a predictive model that maps inputs to targets. For instance, it can predict targets on new inputs.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # **Hands-on**: Building a Classifier
#
# * Open file `lecture02-hands_on-empty.ipynb` and follow the instructions there.
# * The "solved" version of the hands-on exercise will appear at noon.

# %% editable=true slideshow={"slide_type": "skip"} tags=[]
