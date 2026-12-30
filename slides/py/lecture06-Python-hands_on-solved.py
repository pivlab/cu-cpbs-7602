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
# # Lecture 6, hands-on: Evaluating a classification model
# *(CPBS 7602: Introduction to Big Data in the Biomedical Sciences)*
#
# By __Milton Pividori__<br>Department of Biomedical Informatics<br>University of Colorado Anschutz Medical Campus
#
# (adapted from [PyCon 2015 scikit-learn tutorial](https://github.com/jakevdp/sklearn_pycon2015) by Jake VanderPlas)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# # Validation and Model Selection

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# In this section, we'll look at *model evaluation* and the tuning of *hyperparameters*, which are parameters that define the model.

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
import matplotlib.pyplot as plt
import numpy as np

np.random.seed(0)

# Use seaborn for plotting defaults
import seaborn as sns

sns.set()

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Validating Models
#
# One of the most important parts of machine learning is **model validation**: checking how well your model fits a given dataset. But there are some pitfalls you need to watch out for.
#
# Consider the digits example we've been looking at previously. How might we check how well our model fits the data?

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
from sklearn.datasets import load_digits

digits = load_digits()
X = digits.data
y = digits.target

# %%
X

# %%
y

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Let's fit a [`K-neighbors`](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html) classifier.

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier(n_neighbors=1)
knn.fit(X, y)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Now we'll use this classifier to *predict* labels for the data.

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
y_pred = knn.predict(X)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Finally, we can check how well our prediction did:

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
print(f"{np.sum(y == y_pred)} / {len(y)} correct")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# It seems we have a perfect classifier!
#
# **Question:** What's wrong with this?

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Validation Sets
#
# Above we made the mistake of testing our data on the same dataset that was used for training. **This is not generally a good idea.** If we optimize our estimator this way, we will tend to **overfit** the data: that is, we will learn the noise.
#
# A better way to test a model is to use a hold-out set that is not used in training. We can use scikit-learn's train/test split utility:

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y)
X_train.shape, X_test.shape

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Now we train on the training data, and validate on the test data:

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
knn = KNeighborsClassifier(n_neighbors=1)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)
print(f"{np.sum(y_test == y_pred)} / {len(y_test)} correct")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# This gives us a more reliable estimate of how our model is doing.
#
# The metric we're using here, comparing the number of matches to the total number of samples, is known as the **accuracy score**, and can be computed using the following routine:

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
from sklearn.metrics import accuracy_score

accuracy_score(y_test, y_pred)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# This can also be computed directly from the ``model.score`` method:

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
knn.score(X_test, y_test)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Using this, we can ask how this changes as we change the model parameters, in this case the number of neighbors:

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
for n_neighbors in [1, 5, 10, 20, 30]:
    knn = KNeighborsClassifier(n_neighbors)
    knn.fit(X_train, y_train)
    print(n_neighbors, knn.score(X_test, y_test))

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# We see that in this case, a small number of neighbors seems to be the best option.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Cross-Validation
#
# One problem with validation sets is that you "lose" some of the data. Above, we've only used 3/4 of the data for training, and used 1/4 for validation. Another option is to use **2-fold cross-validation**, where we split the sample in half and perform the validation twice:

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
X1, X2, y1, y2 = train_test_split(X, y, test_size=0.5, random_state=0)
X1.shape, X2.shape

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
print(KNeighborsClassifier(1).fit(X2, y2).score(X1, y1))
print(KNeighborsClassifier(1).fit(X1, y1).score(X2, y2))

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Thus a two-fold cross-validation gives us two estimates of the score for that parameter.
#
# Because this is a bit of a pain to do by hand, scikit-learn has a utility routine to help:

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
from sklearn.model_selection import cross_val_score

cv = cross_val_score(KNeighborsClassifier(1), X, y, cv=2)
print(cv.mean())

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### K-fold Cross-Validation
#
# Here we've used 2-fold cross-validation. This is just one specialization of $K$-fold cross-validation, where we split the data into $K$ chunks and perform $K$ fits, where each chunk gets a turn as the validation set.
# We can do this by changing the ``cv`` parameter above. Let's do 10-fold cross-validation:

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
cross_val_score(KNeighborsClassifier(1), X, y, cv=10)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# This gives us an even better idea of how well our model is doing.

# %% [markdown]
# ## Overfitting, Underfitting and Model Selection

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Now that we've gone over the basics of validation, and cross-validation, it's time to go into even more depth regarding model selection.
#
# The issues associated with validation and
# cross-validation are some of the most important
# aspects of the practice of machine learning. Selecting the optimal model
# for your data is vital and is a part of the problem that is not often
# appreciated by machine learning practitioners.
#
# Of core importance is the following question:
#
# **If our estimator is underperforming, how should we move forward?**
#
# - Should we use a simpler or more complicated model?
# - Should we add more features to each observed data point?
# - Should we add more training samples?
#
# The answer is often counter-intuitive. In particular, **sometimes using a
# more complicated model will give _worse_ results.** Also, **sometimes adding
# training data will not improve your results.** The ability to determine
# what steps will improve your model is what separates successful machine
# learning practitioners from unsuccessful ones.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Illustration of the Bias-Variance Tradeoff
#
# For this section, we'll work with a simple 1D regression problem. This will help us
# easily visualize the data and the model, and the results generalize easily to higher-dimensional
# datasets.  We'll explore a simple **linear regression** problem.
# This can be accomplished within scikit-learn with the `sklearn.linear_model` module.
#
# We'll create a simple nonlinear function that we'd like to fit.


# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
def test_func(x, err=0.5):
    y = 10 - 1.0 / (x + 0.1)
    if err > 0:
        y = np.random.normal(y, err)
    return y


# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Now let's create a realization of this dataset:


# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
def make_data(N=40, error=1.0, random_seed=1):
    # randomly sample the data
    np.random.seed(1)
    X = np.random.random(N)[:, np.newaxis]
    y = test_func(X.ravel(), error)

    return X, y


# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
X, y = make_data(40, error=1)
plt.scatter(X.ravel(), y)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Now say we want to perform a regression on this data. Let's use the built-in linear regression function to compute a fit:

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
X_test = np.linspace(-0.1, 1.1, 500)[:, None]

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

model = LinearRegression()
model.fit(X, y)
y_test = model.predict(X_test)

plt.scatter(X.ravel(), y)
plt.plot(X_test.ravel(), y_test)
plt.title(f"mean squared error: {mean_squared_error(model.predict(X), y):.3g}")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# We have fit a straight line to the data, but clearly this model is not a good choice. We say that this model is **biased**, or that it **underfits** the data.
#
# Let's try to improve this by creating a more complicated model. We can do this by adding degrees of freedom and computing a polynomial regression over the inputs. Scikit-learn makes this easy with the ``PolynomialFeatures`` preprocessor, which can be pipelined with a linear regression.
#
# Let's make a convenience routine to do this:

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures


def PolynomialRegression(degree=2, **kwargs):
    return make_pipeline(PolynomialFeatures(degree), LinearRegression(**kwargs))


# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Now we'll use this to fit a quadratic curve to the data.

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
model = PolynomialRegression(2)
model.fit(X, y)
y_test = model.predict(X_test)

plt.scatter(X.ravel(), y)
plt.plot(X_test.ravel(), y_test)
plt.title(f"mean squared error: {mean_squared_error(model.predict(X), y):.3g}")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# This reduces the mean squared error and makes a much better fit. What happens if we use an even higher-degree polynomial?

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
model = PolynomialRegression(30)
model.fit(X, y)
y_test = model.predict(X_test)

plt.scatter(X.ravel(), y)
plt.plot(X_test.ravel(), y_test)
plt.title(f"mean squared error: {mean_squared_error(model.predict(X), y):.3g}")
plt.ylim(-4, 14)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# When we increase the degree to this extent, it's clear that the resulting fit is no longer reflecting the true underlying distribution but is more sensitive to the noise in the training data. For this reason, we call it a **high-variance model**, and we say that it **overfits** the data.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Detecting Overfitting with Validation Curves
#
# Clearly, computing the error on the training data is not enough (we saw this previously). As above, we can use **cross-validation** to get a better handle on how the model fit is working.
#
# Let's do this here, again using the ``validation_curve`` utility. To make things more clear, we'll use a slightly larger dataset:

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
X, y = make_data(120, error=1.0)
plt.scatter(X, y)

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
from sklearn.model_selection import validation_curve


def rms_error(model, X, y):
    y_pred = model.predict(X)
    return np.sqrt(np.mean((y - y_pred) ** 2))


degree = np.arange(0, 18)
val_train, val_test = validation_curve(
    PolynomialRegression(),
    X,
    y,
    param_name="polynomialfeatures__degree",
    param_range=degree,
    cv=7,
    scoring=rms_error,
)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Now let's plot the validation curves:


# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
def plot_with_err(x, data, **kwargs):
    mu, std = data.mean(1), data.std(1)
    lines = plt.plot(x, mu, "-", **kwargs)
    plt.fill_between(
        x,
        mu - std,
        mu + std,
        edgecolor="none",
        facecolor=lines[0].get_color(),
        alpha=0.2,
    )


plot_with_err(degree, val_train, label="training scores")
plot_with_err(degree, val_test, label="validation scores")
plt.xlabel("degree")
plt.ylabel("rms error")
plt.legend()

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Notice the trend here, which is common for this type of plot.
#
# 1. For a small model complexity, the training error and validation error are very similar. This indicates that the model is **underfitting** the data: it doesn't have enough complexity to represent the data. Another way of putting it is that this is a **high-bias** model.
#
# 2. As the model complexity grows, the training and validation scores diverge. This indicates that the model is **overfitting** the data: it has so much flexibility that it fits the noise rather than the underlying trend. Another way of putting it is that this is a **high-variance** model.
#
# 3. Note that the training score (nearly) always improves with model complexity. This is because a more complicated model can fit the noise better, so the model improves. The validation score generally has a sweet spot, which here is around 5 terms.
#
# Here's our best-fit model according to the cross-validation:

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
model = PolynomialRegression(4).fit(X, y)
plt.scatter(X, y)
plt.plot(X_test, model.predict(X_test))

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Detecting Data Sufficiency with Learning Curves
#
# As you might guess, the exact turning-point of the tradeoff between bias and variance is highly dependent on the number of training points used. Here we'll illustrate the use of *learning curves*, which display this property.
#
# The idea is to plot the mean-squared-error for the training and test set as a function of *Number of Training Points*.

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
from sklearn.model_selection import learning_curve


def plot_learning_curve(degree=3):
    train_sizes = np.linspace(0.05, 1, 20)
    N_train, val_train, val_test = learning_curve(
        PolynomialRegression(degree),
        X,
        y,
        train_sizes=train_sizes,
        cv=5,
        scoring=rms_error,
    )
    plot_with_err(N_train, val_train, label="training scores")
    plot_with_err(N_train, val_test, label="validation scores")
    plt.xlabel("Training Set Size")
    plt.ylabel("rms error")
    plt.ylim(0, 3)
    # plt.xlim(5, 80)
    plt.legend()


# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Let's see what the learning curves look like for a linear model:

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
plot_learning_curve(1)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# This shows a typical learning curve: for very few training points, there is a large separation between the training and test error, which indicates **overfitting**. Given the same model, for a large number of training points, the training and testing errors converge, which indicates potential **underfitting**.
#
# It is easy to see that, in this plot, if you'd like to reduce the MSE down to the nominal value of 1.0 (which is the magnitude of the scatter we put in when constructing the data), then adding more samples will *never* get you there. For $d=1$, the two curves have converged and cannot move lower. What about for a larger value of $d$?

# %% collapsed=false editable=true jupyter={"outputs_hidden": false} slideshow={"slide_type": ""} tags=[]
plot_learning_curve(3)

# %% [markdown]
# Here we see that by adding more model complexity, we've managed to lower the level of convergence to an rms error of 1.0!
#
# What if we get even more complex?

# %% collapsed=false jupyter={"outputs_hidden": false}
plot_learning_curve(10)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# For an even more complex model, we still converge, but the convergence only happens for *large* amounts of training data.
#
# So we see the following:
#
# - you can **cause the lines to converge** by adding more points or by simplifying the model.
# - you can **bring the convergence error down** only by increasing the complexity of the model.
#
# Thus these curves can give you hints about how you might improve a sub-optimal model. If the curves are already close together, you need more model complexity. If the curves are far apart, you might also improve the model by adding more data.
#
# To make this more concrete, imagine some telescope data in which the results are not robust enough. You must think about whether to spend your valuable telescope time observing *more objects* to get a larger training set or *more attributes of each object* to improve the model. The answer to this question has real consequences and can be addressed using these metrics.

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Summary
#
# We've gone over several useful tools for model validation
#
# - The **Training Score** shows how well a model fits the data it was trained on. This is not a good indication of model effectiveness.
# - The **Validation Score** shows how well a model fits hold-out data. The most effective method is some form of cross-validation, where multiple hold-out sets are used.
# - **Validation Curves** are a plot of validation score and training score as a function of **model complexity**:
#   + when the two curves are close, it indicates *underfitting*
#   + when the two curves are separated, it indicates *overfitting*
#   + the "sweet spot" is in the middle
# - **Learning Curves** are a plot of the validation score and training score as a function of **number of training samples**
#   + when the curves are close, it indicates *underfitting*, and adding more data will not generally improve the estimator.
#   + when the curves are far apart, it indicates *overfitting*, and adding more data may increase the effectiveness of the model.
#
# These tools are powerful means of evaluating your model on your data.

# %%
