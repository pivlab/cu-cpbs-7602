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

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# <style type="text/css">
# .reveal h1 {
#     font-size: 2em;
# }
# </style>
#
# <left><img width=25% src="img/cu_logo.svg"></left>
#
# # Lecture 5: Supervised Learning: Linear Models for Regression and Classification
#
# __Milton Pividori, PhD__<br>Department of Biomedical Informatics<br>University of Colorado Anschutz Medical Campus

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Announcements
#
# * **Course evaluations**
#   * Due **today**, 12/2 at midnight. But course ends on 12/12.
#   * I contacted the CPBS Program Administrator.
#   * Evaluations are useful.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * **Assignment 1, due today, 12/2**

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * **Assignment 2** was uploaded. Due in a week (Dec 9).

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Agenda
#
# ### Part 1: Calculus Review and Gradient Descent
# - Derivatives, partial derivatives, and gradients
# - Gradient descent algorithm and intuition
#
# ### Part 2-3: Linear Regression
# - Gradient descent for linear models
# - Ordinary Least Squares (OLS) algorithm
#
# ### Part 4-6: Logistic Regression
# - Classification and the logistic function
# - Maximum likelihood principle
# - Learning logistic regression models
#
# ### Part 7: Using Linear Models in Practice
# - scikit-learn API for LinearRegression
# - Statistical perspective and model assumptions
#
# ### Hands-on Exercise
# - Apply regression models to real datasets

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Recall: Components of a Supervised Machine Learning Problem
#
# To apply supervised learning, we define a dataset and a learning algorithm.
#
# $$ \underbrace{\text{Dataset}}_\text{Features, Targets} + \underbrace{\text{Learning Algorithm}}_\text{Model Class + Objective + Optimizer } \to \text{Predictive Model} $$
#
# The output is a predictive model that maps inputs to targets. For instance, it can predict targets on new inputs.

# %% [markdown] colab_type="text" editable=true id="08ka9qHWnn6J" slideshow={"slide_type": "slide"} tags=[]
# # Part 1: Calculus Review
#
# Before we present our first supervised learning algorithm, we will do a quick calculus review.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Motivation: Optimization in ML
#
# A machine learning algorithm typically minimizes a loss function $J$, e.g.,:
#
# $$J(\theta)= \frac{1}{2n} \sum_{i=1}^n(y^{(i)}-\theta^\top x^{(i)})^2$$
#
# The optimizer outputs parameters $\theta$ that best "fit" the training dataset $\mathcal{D} = \{(x^{(i)}, y^{(i)}) \mid i = 1,2,...,n\}$.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# We will use a quadratic function as our running example for an objective $J$.

# %% editable=true slideshow={"slide_type": "skip"} tags=[]
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['figure.figsize'] = [8, 4]


# %% editable=true slideshow={"slide_type": ""} tags=[]
def quadratic_function(theta):
    """The cost function, J(theta)."""
    return 0.5*(2*theta-1)**2


# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# We can visualize it.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
# First construct a grid of theta1 parameter pairs and their corresponding
# cost function values.
thetas = np.linspace(-0.2,1,10)
f_vals = quadratic_function(thetas[:,np.newaxis])

plt.plot(thetas, f_vals)
plt.xlabel('Theta')
plt.ylabel('Objective value')
plt.title('Simple quadratic function');


# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# # Calculus Review: Derivatives
#
# The derivative 
#
# $$\frac{d f(\theta_0)}{d \theta}$$ 
#
# of a univariate function $f : \mathbb{R} \to \mathbb{R}$ is the instantaneous rate of change of the function $f(\theta)$ with respect to its parameter $\theta$ at the point $\theta_0$.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
def quadratic_derivative(theta):
    return (2*theta-1)*2


# %% editable=true slideshow={"slide_type": "subslide"} tags=[]
df0 = quadratic_derivative(np.array([[0]])) # derivative at zero
f0 = quadratic_function(np.array([[0]]))
print(f"f(0) = {f0}")
print(f"df(0) = {df0}")
line_length = 0.2

plt.plot(thetas, f_vals)
plt.annotate('', xytext=(0-line_length, f0-line_length*df0), xy=(0+line_length, f0+line_length*df0),
             arrowprops={'arrowstyle': '-', 'lw': 1.5}, va='center', ha='center')
plt.xlabel('Theta')
plt.ylabel('Objective value')
plt.title('Simple quadratic function');

# %% editable=true slideshow={"slide_type": "subslide"} tags=[]
pts = np.array([[0, 0.5, 0.8]]).reshape((3,1))
df0s = quadratic_derivative(pts)
f0s = quadratic_function(pts)

plt.plot(thetas, f_vals)
for pt, f0, df0 in zip(pts.flatten(), f0s.flatten(), df0s.flatten()): 
    plt.annotate('', xytext=(pt-line_length, f0-line_length*df0), xy=(pt+line_length, f0+line_length*df0),
             arrowprops={'arrowstyle': '-', 'lw': 1}, va='center', ha='center')
plt.xlabel('Theta')
plt.ylabel('Objective value')
plt.title('Simple quadratic function');


# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Calculus Review: Partial Derivatives
#
# The partial derivative 
#
# $$\frac{\partial f(\theta)}{\partial \theta_j}$$ 
#
# of a multivariate function $f : \mathbb{R}^d \to \mathbb{R}$ is the derivative of $f$ with respect to $\theta_j$ while all the other dimensions $\theta_k$ for $k\neq j$ are fixed.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Calculus Review: The Gradient
#
# The gradient $\nabla f$ is the vector of all the partial derivatives:
#
# $$ \nabla f (\theta) = \begin{bmatrix}
# \frac{\partial f(\theta)}{\partial \theta_1} \\
# \frac{\partial f(\theta)}{\partial \theta_2} \\
# \vdots \\
# \frac{\partial f(\theta)}{\partial \theta_d}
# \end{bmatrix}.$$
#
# The $j$-th entry of the vector $\nabla f (\theta)$ is the partial derivative $\frac{\partial f(\theta)}{\partial \theta_j}$ of $f$ with respect to the $j$-th component of $\theta$.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Again, we will use a quadratic function as a running example.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
def quadratic_function2d(theta0, theta1):
    """Quadratic objective function, J(theta0, theta1).
    
    The inputs theta0, theta1 are 2d arrays and we evaluate
    the objective at each value theta0[i,j], theta1[i,j].
    We implement it this way so it's easier to plot the
    level curves of the function in 2d.

    Parameters:
    theta0 (np.array): 2d array of first parameter theta0
    theta1 (np.array): 2d array of second parameter theta1
    
    Returns:
    fvals (np.array): 2d array of objective function values
        fvals is the same dimension as theta0 and theta1.
        fvals[i,j] is the value at theta0[i,j] and theta1[i,j].
    """
    theta0 = np.atleast_2d(np.asarray(theta0))
    theta1 = np.atleast_2d(np.asarray(theta1))
    return 0.5*((2*theta1-2)**2 + (theta0-3)**2)


# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Let's visualize this function.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
theta0_grid = np.linspace(-4,7,101)
theta1_grid = np.linspace(-1,4,101)
theta_grid = theta0_grid[np.newaxis,:], theta1_grid[:,np.newaxis]
J_grid = quadratic_function2d(theta0_grid[np.newaxis,:], theta1_grid[:,np.newaxis])

X, Y = np.meshgrid(theta0_grid, theta1_grid)
contours = plt.contour(X, Y, J_grid, 10)
plt.clabel(contours)
plt.axis('equal');


# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Let's write down the gradient of the quadratic function.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
def quadratic_derivative2d(theta0, theta1):
    """Derivative of quadratic objective function.
    
    The inputs theta0, theta1 are 1d arrays and we evaluate
    the derivative at each value theta0[i], theta1[i].

    Parameters:
    theta0 (np.array): 1d array of first parameter theta0
    theta1 (np.array): 1d array of second parameter theta1
    
    Returns:
    grads (np.array): 2d array of partial derivatives
        grads is of the same size as theta0 and theta1
        along first dimension and of size
        two along the second dimension.
        grads[i,j] is the j-th partial derivative 
        at input theta0[i], theta1[i].
    """
    # this is the gradient of 0.5*((2*theta1-2)**2 + (theta0-3)**2)
    grads = np.stack([theta0-3, (2*theta1-2)*2], axis=1)
    grads = grads.reshape([len(theta0), 2])
    return grads


# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# We can visualize the gradient.

# %% editable=true slideshow={"slide_type": "subslide"} tags=[]
theta0_pts, theta1_pts = np.array([2.3, -1.35, -2.3]), np.array([2.4, -0.15, 2.75])
dfs = quadratic_derivative2d(theta0_pts, theta1_pts)
line_length = 0.2

contours = plt.contour(X, Y, J_grid, 10)
for theta0_pt, theta1_pt, df0 in zip(theta0_pts, theta1_pts, dfs):
    plt.annotate('', xytext=(theta0_pt, theta1_pt), 
                     xy=(theta0_pt-line_length*df0[0], theta1_pt-line_length*df0[1]),
                     arrowprops={'arrowstyle': '->', 'lw': 2}, va='center', ha='center')
plt.scatter(theta0_pts, theta1_pts)
plt.clabel(contours)
plt.xlabel('Theta0')
plt.ylabel('Theta1')
plt.title('Gradients of the quadratic function')
plt.axis('equal');

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# <left><img width=25% src="img/cu_logo.svg"></left>
# # Part 1b: Gradient Descent
#
# Next, we will use gradients to define an important algorithm called *gradient descent*.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# # Calculus Review: The Gradient
#
# The gradient $\nabla_\theta f$ further extends the derivative to multivariate functions $f : \mathbb{R}^d \to \mathbb{R}$, and is defined at a point $\theta_0$ as
#
# $$ \nabla_\theta f (\theta_0) = \begin{bmatrix}
# \frac{\partial f(\theta_0)}{\partial \theta_1} \\
# \frac{\partial f(\theta_0)}{\partial \theta_2} \\
# \vdots \\
# \frac{\partial f(\theta_0)}{\partial \theta_d}
# \end{bmatrix}.$$
#
# The $j$-th entry of the vector $\nabla_\theta f (\theta_0)$ is the partial derivative $\frac{\partial f(\theta_0)}{\partial \theta_j}$ of $f$ with respect to the $j$-th component of $\theta$.

# %% editable=true slideshow={"slide_type": "subslide"} tags=[]
theta0_pts, theta1_pts = np.array([2.3, -1.35, -2.3]), np.array([2.4, -0.15, 2.75])
dfs = quadratic_derivative2d(theta0_pts, theta1_pts)
line_length = 0.2

contours = plt.contour(X, Y, J_grid, 10)
for theta0_pt, theta1_pt, df0 in zip(theta0_pts, theta1_pts, dfs):
    plt.annotate('', xytext=(theta0_pt, theta1_pt), 
                     xy=(theta0_pt-line_length*df0[0], theta1_pt-line_length*df0[1]),
                     arrowprops={'arrowstyle': '->', 'lw': 2}, va='center', ha='center')
plt.scatter(theta0_pts, theta1_pts)
plt.clabel(contours)
plt.xlabel('Theta0')
plt.ylabel('Theta1')
plt.title('Gradients of the quadratic function')
plt.axis('equal');

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Gradient Descent: Intuition
#
# Gradient descent is a very common optimization algorithm used in machine learning.
#
# The intuition behind gradient descent is to repeatedly obtain the gradient to determine the direction in which the function decreases most steeply and take a step in that direction.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Gradient Descent: Notation
# More formally, if we want to optimize $J(\theta)$, we start with an initial guess $\theta_0$ for the parameters and repeat the following update until $\theta$ is no longer changing:
# $$ \theta_i := \theta_{i-1} - \alpha \cdot \nabla J(\theta_{i-1}). $$

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=["medium-code"]
# In code, this method may look as follows:
# ```python
# theta, theta_prev = random_initialization()
# while norm(theta - theta_prev) > convergence_threshold:
#     theta_prev = theta
#     theta = theta_prev - step_size * gradient(theta_prev)
# ```
# In the above algorithm, we stop when $||\theta_i - \theta_{i-1}||$ is small.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# It's easy to implement this function in `numpy`.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
convergence_threshold = 2e-1
step_size = 2e-1
theta, theta_prev = np.array([[-2], [3]]), np.array([[0], [0]])
opt_pts = [theta.flatten()]
opt_grads = []

while np.linalg.norm(theta - theta_prev) > convergence_threshold:
    # we repeat this while the value of the function is decreasing
    theta_prev = theta
    gradient = quadratic_derivative2d(*theta).reshape([2,1])
    theta = theta_prev - step_size * gradient
    opt_pts += [theta.flatten()]
    opt_grads += [gradient.flatten()]

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# We can now visualize gradient descent.

# %% editable=true slideshow={"slide_type": "-"} tags=[]
opt_pts = np.array(opt_pts)
opt_grads = np.array(opt_grads)

contours = plt.contour(X, Y, J_grid, 10)
plt.clabel(contours)
plt.scatter(opt_pts[:,0], opt_pts[:,1])

for opt_pt, opt_grad in zip(opt_pts, opt_grads):
    plt.annotate('', xytext=(opt_pt[0], opt_pt[1]), 
                 xy=(opt_pt[0]-0.8*step_size*opt_grad[0], opt_pt[1]-0.8*step_size*opt_grad[1]),
                 arrowprops={'arrowstyle': '->', 'lw': 2}, va='center', ha='center')

plt.axis('equal');


# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# **Question:** What happens if the `step_size` is too small or too big?

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# <left><img width=25% src="img/cu_logo.svg"></left>
# # Part 2: Gradient Descent in Linear Models
#
# Let's now use gradient descent to derive a supervised learning algorithm for linear models.

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=[]
# # Review: Gradient Descent
# If we want to optimize $J(\theta)$, we start with an initial guess $\theta_0$ for the parameters and repeat the following update:
# $$ \theta_i := \theta_{i-1} - \alpha \cdot \nabla_\theta J(\theta_{i-1}). $$
#
# As code, this method may look as follows:
# ```python
# theta, theta_prev = random_initialization()
# while norm(theta - theta_prev) > convergence_threshold:
#     theta_prev = theta
#     theta = theta_prev - step_size * gradient(theta_prev)
# ```

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Review: Linear Model Family
#
# A linear model has the form
# \begin{align*}
# y & = \theta_0 + \theta_1 \cdot x_1 + \theta_2 \cdot x_2 + ... + \theta_d \cdot x_d
# \end{align*}
# where $x \in \mathbb{R}^d$ is a vector of features and $y$ is the target. The $\theta_j$ are the *parameters* of the model.
#
# By using the notation $x_0 = 1$, we can represent the model in a vectorized form
# $$ f_\theta(x) = \sum_{j=0}^d \theta_j \cdot x_j = \theta^\top x. $$

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Let's define our model in Python.

# %% editable=true slideshow={"slide_type": "-"} tags=[]
def f(X, theta):
    """The linear model we are trying to fit.
    
    Parameters:
    theta (np.array): d-dimensional vector of parameters
    X (np.array): (n,d)-dimensional data matrix
    
    Returns:
    y_pred (np.array): n-dimensional vector of predicted targets
    """
    return X.dot(theta)


# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # An Objective: Mean Squared Error
#
# We pick $\theta$ to minimize the mean squared error (MSE). Slight variants of this objective are also known as the residual sum of squares (RSS) or the sum of squared residuals (SSR).
# $$J(\theta)= \frac{1}{2n} \sum_{i=1}^n(y^{(i)}-\theta^\top x^{(i)})^2$$
# In other words, we are looking for the best compromise in $\theta$ over all the data points.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Let's implement the mean squared error.

# %% editable=true slideshow={"slide_type": "-"} tags=[]
def mean_squared_error(theta, X, y):
    """The cost function, J, describing the goodness of fit.
    
    Parameters:
    theta (np.array): d-dimensional vector of parameters
    X (np.array): (n,d)-dimensional design matrix
    y (np.array): n-dimensional vector of targets
    """
    return 0.5*np.mean((y-f(X, theta))**2)


# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# **Question:** What's next if we want to minimize this function?

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Mean Squared Error: Partial Derivatives
#
# Let's work out the derivatives for $\frac{1}{2} \left( f_\theta(x^{(i)}) - y^{(i)} \right)^2,$ the MSE of a linear model $f_\theta$ for one training example $(x^{(i)}, y^{(i)})$, which we denote $J^{(i)}(\theta)$.
#
# \begin{align*}
# \frac{\partial}{\partial \theta_j} J^{(i)}(\theta) & = \frac{\partial}{\partial \theta_j} \left(\frac{1}{2} \left( f_\theta(x^{(i)}) - y^{(i)} \right)^2\right) \\
# & = \left( f_\theta(x^{(i)}) - y^{(i)} \right) \cdot \frac{\partial}{\partial \theta_j} \left( f_\theta(x^{(i)}) - y^{(i)} \right) \\
# & = \left( f_\theta(x^{(i)}) - y^{(i)} \right) \cdot \frac{\partial}{\partial \theta_j} \left( \sum_{k=0}^d \theta_k \cdot x^{(i)}_k - y^{(i)} \right) \\
# & = \left( f_\theta(x^{(i)}) - y^{(i)} \right) \cdot x^{(i)}_j
# \end{align*}

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Mean Squared Error: The Gradient
#
# We can use this derivation to obtain an expression for the gradient of the MSE for a linear model
#
# \begin{align*}
# \small
# {\tiny \nabla_\theta J^{(i)} (\theta)} = \begin{bmatrix}
# \frac{\partial J^{(i)}(\theta)}{\partial \theta_0} \\
# \frac{\partial J^{(i)}(\theta)}{\partial \theta_1} \\
# \vdots \\
# \frac{\partial J^{(i)}(\theta)}{\partial \theta_d}
# \end{bmatrix}
# =
# \begin{bmatrix}
# \left( f_\theta(x^{(i)}) - y^{(i)} \right) \cdot x^{(i)}_0 \\
# \left( f_\theta(x^{(i)}) - y^{(i)} \right) \cdot x^{(i)}_1 \\
# \vdots \\
# \left( f_\theta(x^{(i)}) - y^{(i)} \right) \cdot x^{(i)}_d
# \end{bmatrix}
# =
# \left( f_\theta(x^{(i)}) - y^{(i)} \right) \cdot x^{(i)}
# \end{align*}

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Note that the MSE over the entire dataset is $J(\theta) = \frac{1}{n}\sum_{i=1}^n J^{(i)}(\theta)$. Therefore:
#
# \begin{align*}
# \nabla_\theta J (\theta) = \begin{bmatrix}
# \frac{\partial J(\theta)}{\partial \theta_0} \\
# \frac{\partial J(\theta)}{\partial \theta_1} \\
# \vdots \\
# \frac{\partial J(\theta)}{\partial \theta_d}
# \end{bmatrix}
# =
# \frac{1}{n}\sum_{i=1}^n
# \begin{bmatrix}
# \frac{\partial J^{(i)}(\theta)}{\partial \theta_0} \\
# \frac{\partial J^{(i)}(\theta)}{\partial \theta_1} \\
# \vdots \\
# \frac{\partial J^{(i)}(\theta)}{\partial \theta_d}
# \end{bmatrix}
# =
# \frac{1}{n} \sum_{i=1}^n \left( f_\theta(x^{(i)}) - y^{(i)} \right) \cdot x^{(i)}
# \end{align*}

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Let's implement the gradient.

# %% editable=true slideshow={"slide_type": "-"} tags=[]
def mse_gradient(theta, X, y):
    """The gradient of the cost function.
    
    Parameters:
    theta (np.array): d-dimensional vector of parameters
    X (np.array): (n,d)-dimensional design matrix
    y (np.array): n-dimensional vector of targets
    
    Returns:
    grad (np.array): d-dimensional gradient of the MSE
    """
    return np.mean((f(X, theta) - y) * X.T, axis=1)


# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Recall: The UCI Diabetes Dataset
#
# In this section, we are going to again use the UCI Diabetes Dataset.
# * For each patient we have a access to their BMI and an estimate of diabetes risk (from 0-400).
# * We are interested in understanding how BMI affects an individual's diabetes risk.

# %% editable=true slideshow={"slide_type": "subslide"} tags=[]
# %matplotlib inline
import matplotlib.pyplot as plt
plt.rcParams['figure.figsize'] = [8, 4]

import numpy as np
import pandas as pd
from sklearn import datasets

# Load the diabetes dataset
X, y = datasets.load_diabetes(return_X_y=True, as_frame=True)

# add an extra column of ones
X['one'] = 1

# Collect 20 data points and only use bmi dimension
X_train = X.iloc[-20:].loc[:, ['bmi', 'one']]
y_train = y.iloc[-20:] / 300

plt.scatter(X_train.loc[:,['bmi']], y_train,  color='black')
plt.xlabel('Body Mass Index (BMI)')
plt.ylabel('Diabetes Risk')

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=["medium-code"]
# # Gradient Descent for Linear Regression
#
# Putting this together with the gradient descent algorithm, we obtain a learning method for training linear models.
#
#
# ```python
# theta, theta_prev = random_initialization()
# while abs(J(theta) - J(theta_prev)) > conv_threshold:
#     theta_prev = theta
#     theta = theta_prev - step_size * (f(x, theta)-y) * x
# ```
#
# This update rule is also known as the Least Mean Squares (LMS) or Widrow-Hoff learning rule.

# %% editable=true slideshow={"slide_type": "subslide"} tags=[]
threshold = 1e-3
step_size = 4e-1
theta, theta_prev = np.array([2,1]), np.ones(2,)
opt_pts = [theta]
opt_grads = []
iter_i = 0

while np.linalg.norm(theta - theta_prev) > threshold:
    if iter_i % 100 == 0:
        print('Iteration %d. MSE: %.6f' % (iter_i, mean_squared_error(theta, X_train, y_train)))
    theta_prev = theta
    gradient = mse_gradient(theta, X_train, y_train)
    theta = theta_prev - step_size * gradient
    opt_pts += [theta]
    opt_grads += [gradient]
    iter_i += 1

# %% editable=true slideshow={"slide_type": "subslide"} tags=[]
x_line = np.stack([np.linspace(-0.1, 0.1, 10), np.ones(10,)])
y_line = opt_pts[-1].dot(x_line)

plt.scatter(X_train.loc[:,['bmi']], y_train,  color='black')
plt.plot(x_line[0], y_line)
plt.xlabel('Body Mass Index (BMI)')
plt.ylabel('Diabetes Risk');

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# <left><img width=25% src="img/cu_logo.svg"></left>
# # Part 3: Ordinary Least Squares
#
# In practice, there is a more effective way than gradient descent to find linear model parameters.
#
# This method will produce our first non-toy algorithm: Ordinary Least Squares.

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=[]
# # The UCI Diabetes Dataset
#
# In this section, we are going to again use the UCI Diabetes Dataset.
# * For each patient we have a access to a measurement of their body mass index (BMI) and a quantitative diabetes risk score (from 0-300). 
# * We are interested in understanding how BMI affects an individual's diabetes risk.

# %% editable=true slideshow={"slide_type": "skip"} tags=[]
# %matplotlib inline
import matplotlib.pyplot as plt
plt.rcParams['figure.figsize'] = [8, 4]

import numpy as np
import pandas as pd
from sklearn import datasets

# Load the diabetes dataset
X, y = datasets.load_diabetes(return_X_y=True, as_frame=True)

# add an extra column of ones
X['one'] = 1

# Collect 20 data points
X_train = X.iloc[-20:]
y_train = y.iloc[-20:]

plt.scatter(X_train.loc[:,['bmi']], y_train,  color='black')
plt.xlabel('Body Mass Index (BMI)')
plt.ylabel('Diabetes Risk')

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Notation: Design Matrix
#
# <!-- Suppose that we have a dataset of size $n$ (e.g., $n$ patients), indexed by $i=1,2,...,n$. Each $x^{(i)}$ is a vector of $d$ features. -->
#
# Machine learning algorithms are most easily defined in the language of linear algebra. Therefore, it will be useful to represent the entire dataset as one matrix $X \in \mathbb{R}^{n \times d}$, of the form:
#
# $$ X = \begin{bmatrix}
# x^{(1)}_1 & x^{(1)}_2 & \ldots & x^{(1)}_d \\
# x^{(2)}_1 & x^{(2)}_2 & \ldots & x^{(2)}_d \\
# \vdots \\
# x^{(n)}_1 & x^{(n)}_2 & \ldots & x^{(n)}_d
# \end{bmatrix}
# =
# \begin{bmatrix}
# - & (x^{(1)})^\top & - \\
# - & (x^{(2)})^\top & - \\
# & \vdots & \\
# - & (x^{(n)})^\top & - \\
# \end{bmatrix}
# .$$

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# We can view the design matrix for the diabetes dataset.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
X_train.head()

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Notation: Target Vector
#
#
# Similarly, we can vectorize the target variables into a vector $y \in \mathbb{R}^n$ of the form
# $$ y = \begin{bmatrix}
# y^{(1)} \\
# y^{(2)} \\
# \vdots \\
# y^{(n)}
# \end{bmatrix}.$$

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Squared Error in Matrix Form
#
# Recall that we may fit a linear model by choosing $\theta$ that minimizes the squared error:
# $$J(\theta)=\frac{1}{2}\sum_{i=1}^n(y^{(i)}-\theta^\top x^{(i)})^2$$

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# We can write this sum in matrix-vector form as:
# $$J(\theta) = \frac{1}{2} (y-X\theta)^\top(y-X\theta) = \frac{1}{2} \|y-X\theta\|^2,$$
# where $X$ is the design matrix and $\|\cdot\|$ denotes the Euclidean norm.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # The Gradient of the Squared Error
#
# We can compute the gradient of the mean squared error as follows.
#
# \begin{align*}
# \nabla_\theta J(\theta) 
# & = \nabla_\theta \frac{1}{2} (X \theta - y)^\top  (X \theta - y) \\
# & = \frac{1}{2} \nabla_\theta \left( (X \theta)^\top  (X \theta) - (X \theta)^\top y - y^\top (X \theta) + y^\top y \right) \\
# & = \frac{1}{2} \nabla_\theta \left( \theta^\top  (X^\top X) \theta - 2(X \theta)^\top y \right) \\
# & = \frac{1}{2} \left( 2(X^\top X) \theta - 2X^\top y \right) \\
# & = (X^\top X) \theta - X^\top y
# \end{align*}
#
# We used the facts that $a^\top b = b^\top a$ (line 3), that $\nabla_x b^\top x = b$ (line 4), and that $\nabla_x x^\top A x = 2 A x$ for a symmetric matrix $A$ (line 4).

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Normal Equations
#
# <!-- We know from calculus that a function is minimized when its derivative is set to zero. In our case, our objective function is a (multivariate) quadratic; hence it only has one minimum, which is the global minimum.
#  -->
# Setting the above derivative to zero, we obtain the *normal equations*:
# $$ (X^\top X) \theta = X^\top y.$$
#
# Hence, the value $\theta^*$ that minimizes this objective is given by:
# $$ \theta^* = (X^\top X)^{-1} X^\top y.$$

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# Note that we assumed that the matrix $(X^\top X)$ is invertible.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Let's apply the normal equations.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
import numpy as np

theta_best = np.linalg.inv(X_train.T.dot(X_train)).dot(X_train.T).dot(y_train)
theta_best_df = pd.DataFrame(data=theta_best[np.newaxis, :], columns=X.columns)
theta_best_df

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# We can now use our estimate of theta to compute predictions for 3 new data points.

# %% slideshow={"slide_type": "-"}
# Collect 3 data points for testing
X_test = X.iloc[:3]
y_test = y.iloc[:3]

# generate predictions on the new patients
y_test_pred = X_test.dot(theta_best)

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Let's visualize these predictions.

# %% editable=true slideshow={"slide_type": ""} tags=[]
# visualize the results
plt.xlabel('Body Mass Index (BMI)')
plt.ylabel('Diabetes Risk')
plt.scatter(X_train.loc[:, ['bmi']], y_train)
plt.scatter(X_test.loc[:, ['bmi']], y_test, color='red', marker='o')
plt.plot(X_test.loc[:, ['bmi']], y_test_pred, 'x', color='red', mew=3, markersize=8)
plt.legend(['Initial patients', 'New patients', 'Model predictions', 'New patients'])

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Algorithm: Ordinary Least Squares (OLS)
#
# * __Type__: Supervised learning (regression)
# * __Model family__: Linear models
# * __Objective function__: Mean squared error
# * __Optimizer__: Normal equations

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# <left><img width=25% src="img/cu_logo.svg"></left>
# # Part 4: Logistic Regression
#
# Although it has "regression" in its name, Logistic Regression is a classification algorithm.
#
# The previous algorithm, OLS, is a linear approach for regression.
# Logistic Regression is a linear approach for classification.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Classification
#
# The previous algorithm, OLS, is a regression algorithm.
#
# We will next look at a linear approach for classification.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Review: Regression vs. Classification
#
# Consider a training dataset $\mathcal{D} = \{(x^{(1)}, y^{(1)}), (x^{(2)}, y^{(2)}), \ldots, (x^{(n)}, y^{(n)})\}$.
#
# We distinguish between supervised learning problems depending on the targets $y^{(i)}$:
#
# 1. __Regression__: The target space is continuous: $\mathcal{Y} \subseteq \mathbb{R}$.
# 2. __Classification__: The target space is discrete: $\mathcal{Y} = \{y_1, y_2, \ldots y_K\}$. <br>
#    <span style='color: gray'>Each of the $K$ discrete values corresponds to a *class* that we want to predict</span>

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=[]
# # Review: Binary Classification
#
# An important special case of classification is when the number of classes $K=2$.
#
# In this case, we have an instance of a *binary classification* problem.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Review: Classifying Iris Flowers
#
# Our running example for classification problems will be the __iris flower dataset__. 
#
# This is a classical dataset originally published by [R. A. Fisher](https://en.wikipedia.org/wiki/Ronald_Fisher) in 1936. 
# <!-- Nowadays, it's often used for demonstrating machine learning algorithms. -->
#
# <center><img width=70% src="img/iris.png"/> <br>
# <small style='color: gray;'>Image source: <a href="https://www.datacamp.com/tutorial/machine-learning-in-r">Machine Learning in R for Beginners</a></small></center>

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Let's import the dataset from `sklearn`.

# %% editable=true slideshow={"slide_type": "-"} tags=[]
import warnings; warnings.filterwarnings('ignore')
from sklearn import datasets
iris = datasets.load_iris(as_frame=True)
print(iris.DESCR)

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Below, we print out five random rows of this dataset.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
import pandas as pd
iris_X, iris_y = iris.data, iris.target
pd.concat([iris_X, iris_y], axis=1).sample(5) # sample 5 random rows from the data

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Understanding Classification
#
# How is classification different from regression?
# * **Regression**: fit a curve that passes close to the targets $y^{(i)}$.
# * **Classification**: find boundaries separating the classes in the feature space
# * Classification model outputs often have a simple **probabilistic interpretation**: <br>
#   <span style='color: gray'>they are probabilities that a data point belongs to a given class</span>

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Let's look at an example on the Iris dataset. We visualize this dataset using the first 2 attributes using `matplotlib`.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
import matplotlib.pyplot as plt # Code from: https://scikit-learn.org/stable/auto_examples/datasets/plot_iris_dataset.html
plt.rcParams.update({ "figure.figsize": [6, 2], "figure.dpi": 150})
p1 = plt.scatter(iris_X.iloc[:, 0], iris_X.iloc[:, 1], c=iris_y, edgecolor='k', s=50, cmap=plt.cm.Paired)
plt.xlabel('Sepal Length'); plt.ylabel('Sepal Width')
plt.legend(handles=p1.legend_elements()[0], labels=['Setosa', 'Versicolour', 'Virginica'], loc='lower right');

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Let's train a classification algorithm called __logistic regression__.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
from sklearn.linear_model import LogisticRegression

logreg = LogisticRegression(C=1e5)
X, Y = iris_X.to_numpy()[:,:2], iris_y.copy()
logreg.fit(X, Y);

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# Remember: logistic regression is actually a __classification__ algorithm.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# The regions below are predicted to be associated with the blue, brown, and yellow classes. The lines between them are the decision boundaries.

# %% editable=true slideshow={"slide_type": ""} tags=[]
import numpy as np
xx, yy = np.meshgrid(np.arange(4, 8.2, .02), np.arange(1.8, 4.5, .02))
Z = logreg.predict(np.c_[xx.ravel(), yy.ravel()])

# Put the result into a color plot
plt.pcolormesh(xx, yy, Z.reshape(xx.shape), cmap=plt.cm.Paired)

# Plot also the training points
plt.scatter(X[:, 0], X[:, 1], c=Y, edgecolors='k', cmap=plt.cm.Paired, s=50)
plt.xlabel('Sepal Length'); plt.ylabel('Sepal Width');

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# **Question**: how does this differ from a decision tree?

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # How Does Logistic Regression Work?
#
# We are now going to define how logistic regression works.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Binary Classification 
#
# + We will to start by looking at __binary__ (two-class) classification. 
# + To keep things simple, we will use the Iris dataset.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# We will attempt to distinguish class 0 *(Iris Setosa)* from the other two classes, using only the first two features in the dataset

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
iris_y2 = iris_y.copy()
iris_y2[iris_y2==2] = 1  # rename class two to class one

# plot also the training points
p1 = plt.scatter(iris_X.iloc[:, 0], iris_X.iloc[:, 1], c=iris_y2, edgecolor='k', s=60, cmap=plt.cm.Paired)
plt.xlabel('Sepal Length'); plt.ylabel('Sepal Width')
plt.legend(handles=p1.legend_elements()[0], labels=['Setosa', 'Non-Setosa'], loc='lower right');

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Review: Ordinary Least Squares
#
# Recall that in ordinary least squares, we fit a linear model of the form
# $$ f(x) = \sum_{j=0}^d \theta_j \cdot x_j = \theta^\top x. $$

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# It minimizes the mean squared error (MSE)
# $$J(\theta)= \frac{1}{2n} \sum_{i=1}^n(y^{(i)}-\theta^\top x^{(i)})^2$$
# on a dataset $\{(x^{(1)}, y^{(1)}), (x^{(2)}, y^{(2)}), \ldots, (x^{(n)}, y^{(n)})\}$.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# We could use least squares to solve our classification problem, setting $\mathcal{Y} = \{0, 1\}$.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
from sklearn.linear_model import LinearRegression

linreg = LinearRegression()
X, Y = iris_X.to_numpy()[:,:2], iris_y2
linreg.fit(X, Y);

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Ordinary least squares returns a decision boundary that is not unreasonable.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
# Plot the decision boundary by assigning a color to each point in the mesh
x_min, x_max = X[:, 0].min() - .5, X[:, 0].max() + .5
y_min, y_max = X[:, 1].min() - .5, X[:, 1].max() + .5
h = .02  # step size in the mesh
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
Z = linreg.predict(np.c_[xx.ravel(), yy.ravel()])
Z[Z>0.5] = 1.; Z[Z<0.5] = 0.

plt.pcolormesh(xx, yy, Z.reshape(xx.shape), cmap=plt.cm.Paired)
plt.scatter(X[:, 0], X[:, 1], c=Y, edgecolors='k', cmap=plt.cm.Paired, s=60)
plt.xlabel('Sepal length'); plt.ylabel('Sepal width');


# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# However, applying OLS is problematic for a few reasons.
# * __Unbounded outputs__: There is nothing to prevent outputs larger than one or smaller than zero, which is conceptually wrong
# * __Performance issues:__ At least one point is misclassified, and others are too close to the decision boundary.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Logistic Regression: The Model
#
# Logistic regression is a classification algorithm where $f_\theta$ has the form
# $$ f_\theta(x) = \sigma(\theta^\top x) = \frac{1}{1 + \exp(-\theta^\top x)}. $$
#
# This is a composition of a linear model $\theta^\top x$ with 
# $$ \sigma(z) = \frac{1}{1 + \exp(-z)},$$
# which is the *sigmoid* or *logistic* function.

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=[]
# Note that logistic regression is actually a binary __classification__ algorithm.
#
# The term *regression* is an unfortunate historical misnomer.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # The Logistic Function
#
# To address the fact that the output of linear regression is not in $[0,1]$, we will *squeeze* it into that range using
# $$ \sigma(z) = \frac{1}{1 + \exp(-z)}. $$
# This is known as the *sigmoid* or *logistic* function.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# The logistic function $\sigma : \mathbb{R} \to [0,1]$ "squeezes" points from the real line into $[0,1]$.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
def sigmoid(z):
    return 1/(1+np.exp(-z))

z = np.linspace(-5, 5)
plt.plot(z, sigmoid(z))
plt.xlabel('$z$'); plt.ylabel(r'$\sigma(z)$');

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # The Logistic Function: Properties
#
# The sigmoid function is defined as
# $$ \sigma(z) = \frac{1}{1 + \exp(-z)}. $$
# A few observations:

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * The function tends to 1 as $z \to \infty$ and tends to 0 as $z \to -\infty$.
# * Thus, models of the form $\sigma(\theta^\top x)$ output values between 0 and 1, which is suitable for binary classification.
# * It is easy to show that the derivative of $\sigma(z)$ has a simple form:
# $\frac{d\sigma}{dz} = \sigma(z)(1-\sigma(z)).$

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Probabilistic Interpretations
#
# The logistic model can be interpreted to output a probability, and defines a conditional probability distribution as follows:
#
# \begin{align*}
# P_\theta(y=1 | x) & = \sigma(\theta^\top x) \\
# P_\theta(y=0 | x) & = 1-\sigma(\theta^\top x).
# \end{align*}
#
# Recall that a probability over $y\in \{0,1\}$ is called Bernoulli.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# <left><img width=25% src="img/cu_logo.svg"></left>
# # Part 5: Maximum Likelihood
#
# In order to train a logistic regression model, we need to define an objective.
#
# We derive this objective using the principle of maximum likelihood.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Recall: Supervised Learning Models
#
# A model is a function $f_\theta$ that maps inputs $x \in \mathcal{X}$ to targets $y \in \mathcal{Y}$.
#
# \begin{align*}
# \\
# \textbf{Model Type} & & \textbf{How To Use} & & \textbf{Example} \\
# f_\theta : \underbrace{\mathcal{X}}_\text{input} \to \underbrace{\mathcal{Y}}_\text{output} & & y_\text{pred} = f_\theta(x) & & y_\text{pred} = \theta^\top x \\
# \\
# \end{align*}
#

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Probabilistic Supervised Learning Models
#
# A probabilistic model parameterizes a *probability* over $y_\text{pred}$ given $x$.
#
# $$P_\theta(y= y_\text{pred} | x)$$

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# Given $x \in \mathcal{X}$, the model outputs a *conditional probability* $P(y|x)$
# over targets $y \in \mathcal{Y}$.
#

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# For example, our logistic regression model $f_\theta$ defines ("parameterizes") a probability distribution $P_\theta(y|x)$ as follows:
#
# \begin{align*}
# P_\theta(y=1 | x) & = \sigma(\theta^\top x) \\
# P_\theta(y=0 | x) & = 1-\sigma(\theta^\top x).
# \end{align*}
#
# For each $x$, $P_\theta(y|x)$ is a valid probability over $y \in \{0,1\}$.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# This is a more general recipe for a probabilistic model:
# * Given an $x$, we have __a formula for $P_\theta(y|x)$__ as a function of $x$ and $\theta$.
# * The formula assigns higher probabilities ("__scores__") to more likely $y$.
# * These __scores sum to 1__ over all $y$, hence they're valid probabilities.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# We usually use the following notation to denote probabilistic models:
#
# \begin{align*}
# P_\theta(y|x) : \mathcal{X} \to \underbrace{(\mathcal{Y} \to [0,1])}_\text{probability $P(y|x)$ over $\mathcal{Y}$}.
# \end{align*}

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Why Probabilistic Models?
#
# There are two reasons why we will be interested in probabilistic models.
#
# * __Confidence Estimation__: Oftentimes, we want to know if the model is certain in its prediction.
# * __Learning Objective__: Probabilistic models can be used to define a principled learning objective.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Conditional Maximum Likelihood
#
# We can train any model that defines a probability distribution $P_\theta(y|x)$ by optimizing
# the *conditional maximum likelihood* objective
# $$
# \max_\theta \ell(\theta) = \max_{\theta} \frac{1}{n}\sum_{i=1}^n \log P_\theta(y^{(i)} | {x}^{(i)}).
# $$
# defined over a dataset $\mathcal{D} = \{(x^{(1)}, y^{(1)}), (x^{(2)}, y^{(2)}), \ldots, (x^{(n)}, y^{(n)})\}$.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# We want to choose the weights such that the true label $y^{(i)}$ has the highest possible probability under $P_\theta(y|x^{(i)})$ for each $x^{(i)}$.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Example: Flipping a Random Coin
#
# $
# \renewcommand{\cm}{\mathcal{M}}
# $
#
# Consider a simple example in which we repeatedly toss a biased coin and record the outcomes.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * There are two possible outcomes: heads ($H$) and tails ($T$). A training dataset consists of tosses of the biased coin, e.g., $\mathcal{D}=\{H,H,T,H,T\}$ 
# * **Assumption:** true probability distribution is $P_{\textrm{data}}(y)$, $y \in \{H,T\}$ 
# * Our task is to determine the probability $\theta$ of seeing heads. 

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Example: Flipping a Random Coin
#
# How should we choose $\theta$ if 3 out of 5 tosses are heads? Let's apply maximum likelihood:

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * Our dataset is $\mathcal{D}=\{y^{(1)},y^{(2)},y^{(3)},y^{(4)},y^{(5)}\}=\{H,H,T,H,T\}$ 
# * Our model is $P_\theta(y)=\theta$ if $y=H$ and $P_\theta(y)=1-\theta$ if $y=T$, and there is a single parameter $\theta \in [0,1]$
# * The likelihood of the data is $L(\theta) = \prod_{i=1}^n P_\theta(y^{(i)})=\theta \cdot \theta \cdot (1-\theta) \cdot \theta \cdot (1-\theta)$.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# We optimize for $\theta$ which makes $\mathcal{D}$ most likely. What is the solution?

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
# our dataset is {H, H, T, H, T}; if theta = P(x=H), we get:
coin_likelihood = lambda theta: theta*theta*(1-theta)*theta*(1-theta)

theta_vals = np.linspace(0,1)
plt.ylabel('Likelihood of the Data'); plt.xlabel(r'Parameter $\theta$')
plt.scatter([0.6], [coin_likelihood(0.6)])
plt.plot(theta_vals, coin_likelihood(theta_vals));


# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# The likelihood $L(\theta)$ is maximized by $\theta=0.6$, which is also what we expect intuitively since 3/5 tosses are heads.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# <left><img width=25% src="img/cu_logo.svg"></left>
#
#
# # Part 6: Learning in Logistic Regression
#
# We will use maximum likelihood to learn the parameters of a logistic regression model.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Logistic Regression
#
# Recall that a logistic model defines ("parameterizes") a probability distribution $P_\theta(y|x) : \mathcal{X} \times \mathcal{Y} \to [0,1]$ as follows:
#
# \begin{align*}
# P_\theta(y=1 | x) & = \sigma(\theta^\top x) \\
# P_\theta(y=0 | x) & = 1-\sigma(\theta^\top x).
# \end{align*}

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# When $y \in \{0,1\}$, can write this more compactly as
# \begin{align*}
# P_\theta(y | x) = \sigma(\theta^\top x)^y \cdot (1-\sigma(\theta^\top x))^{1-y}
# \end{align*}

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Let's implement a logistic regression model in `numpy`.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
def f(X, theta):
    """The sigmoid model we are trying to fit.
    
    Parameters:
    theta (np.array): d-dimensional vector of parameters
    X (np.array): (n,d)-dimensional data matrix
    
    Returns:
    y_pred (np.array): n-dimensional vector of predicted targets
    """
    return sigmoid(X.dot(theta))


# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Applying Maximum Likelihood
#
# Following the principle of maximum likelihood, we want to optimize the following objective defined over a binary classification dataset  $\mathcal{D} = \{(x^{(1)}, y^{(1)}), (x^{(2)}, y^{(2)}), \ldots, (x^{(n)}, y^{(n)})\}$.
#
# \begin{align*}
# \ell(\theta) & = \frac{1}{n}\sum_{i=1}^n \log P_\theta (y^{(i)} \mid x^{(i)}) \\
# & = \frac{1}{n}\sum_{i=1}^n \log \sigma(\theta^\top x^{(i)})^{y^{(i)}} \cdot (1-\sigma(\theta^\top x^{(i)}))^{1-y^{(i)}} \\
# & = \frac{1}{n}\sum_{i=1}^n {y^{(i)}} \cdot \log \sigma(\theta^\top x^{(i)}) + (1-y^{(i)}) \cdot \log (1-\sigma(\theta^\top x^{(i)})).
# \end{align*}
#
# This objective is also often called the log-loss, or cross-entropy.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Observe that this objective asks the model to:
# * Output a large score $\sigma(\theta^\top x^{(i)})$ (a score close to one) if $y^{(i)}=1$
# * Output a score that's small (close to zero) if $y^{(i)}=0$.
#
# \begin{align*}
# \ell(\theta)
# & = \frac{1}{n}\sum_{i=1}^n {y^{(i)}} \cdot \log \sigma(\theta^\top x^{(i)}) + (1-y^{(i)}) \cdot \log (1-\sigma(\theta^\top x^{(i)})).
# \end{align*}

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Let's implement the log-likelihood objective.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
def log_likelihood(theta, X, y):
    """The cost function, J(theta0, theta1) describing the goodness of fit.
    
    We added the 1e-6 term in order to avoid overflow (inf and -inf).
    
    Parameters:
    theta (np.array): d-dimensional vector of parameters
    X (np.array): (n,d)-dimensional design matrix
    y (np.array): n-dimensional vector of targets
    """
    return (y*np.log(f(X, theta) + 1e-6) + (1-y)*np.log(1-f(X, theta) + 1e-6)).mean()


# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Review: Gradient Descent
# If we want to minimize an objective $J(\theta)$, we may start with an initial guess $\theta_0$ for the parameters and repeat the following update:
#
# $$ \theta_i := \theta_{i-1} - \alpha \cdot \nabla_\theta J(\theta_{i-1}). $$

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Gradient of the Log-Likelihood
#
# We want to use gradient descent to maximize the log-likelihood.<br>
# <span style='color: gray'>Hence our objective is $J(\theta) = - \ell(\theta)$</span>
#
# The gradient of the negative log-likelihood is
# \begin{align*}
# \nabla_\theta J (\theta) =  \nabla_\theta \left[-\ell (\theta) \right]= 
# \frac{1}{n} \sum_{i=1}^n \left( \sigma(\theta^\top x^{(i)}) - y^{(i)} \right) \cdot x^{(i)}
# \end{align*}
#
# Interestingly, this expression looks similar to the gradient of the mean squared error, which we derived in the previous lecture.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Let's implement the gradient.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
def loglik_gradient(theta, X, y):
    """The cost function, J(theta0, theta1) describing the goodness of fit.
    
    Parameters:
    theta (np.array): d-dimensional vector of parameters
    X (np.array): (n,d)-dimensional design matrix
    y (np.array): n-dimensional vector of targets
    
    Returns:
    grad (np.array): d-dimensional gradient of the MSE
    """
    return np.mean((f(X, theta)-y) * X.T, axis=1)


# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Let's now implement gradient descent.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
threshold = 5e-5
step_size = 1e-1

theta, theta_prev = np.zeros((3,)), np.ones((3,))
opt_pts = [theta]
opt_grads = []
iter = 0
iris_X['one'] = 1
X_train = iris_X.iloc[:,[0,1,-1]].to_numpy()
y_train = iris_y2.to_numpy()

while np.linalg.norm(theta - theta_prev) > threshold:
    if iter % 50000 == 0:
        print('Iteration %d. Log-likelihood: %.6f' % (iter, log_likelihood(theta, X_train, y_train)))
    theta_prev = theta
    gradient = loglik_gradient(theta, X_train, y_train)
    theta = theta_prev - step_size * gradient
    opt_pts += [theta]
    opt_grads += [gradient]
    iter += 1

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Let's now visualize the result.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
xx, yy = np.meshgrid(np.arange(x_min, x_max, .02), np.arange(y_min, y_max, .02))

# predict using the learned model
Z = f(np.c_[xx.ravel(), yy.ravel(), np.ones(xx.ravel().shape)], theta)
Z[Z<0.5] = 0; Z[Z>=0.5] = 1

plt.pcolormesh(xx, yy, Z.reshape(xx.shape), cmap=plt.cm.Paired)

plt.scatter(X[:, 0], X[:, 1], c=Y, edgecolors='k', cmap=plt.cm.Paired)
plt.xlabel('Sepal length'); plt.ylabel('Sepal width');

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# **Question:** what is the probability of the labels when we approach the decision boundary?

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Observations About Logistic Regression
#
# Logistic regression finds a linear decision boundary.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# This is the set of points for which $P(y=1|x)=P(y=0|x)$. 

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# Equivalently:
# \begin{align*}
# 0 = \log\frac{P(y=1|x)}{P(y=0|x)}
# = \log \frac{\frac{1}{1+\exp(-\theta^\top x)}}{1-\frac{1}{1+\exp(-\theta^\top x)}}
# = \theta^\top x
# \end{align*}
# The set of $x$ for which $0=\theta^\top x$ is a linear surface.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Unlike least squares, we don't have a closed form solution (a formula) for the optimal $\theta$. 
#
# We can nonetheless find it numerically via gradient descent.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Algorithm: Logistic Regression
#
# * __Type__: Supervised learning (binary classification)
# * __Model family__: Linear decision boundaries.
# * __Objective function__: Cross-entropy, a special case of log-likelihood.
# * __Optimizer__: Gradient descent.
# * __Probabilistic interpretation__: Parametrized Bernoulli distribution.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Multi-Class Classification
#
# Softmax regression is an extension of logistic regression to an arbitrary number of classes.
#
# In this lecture, we won't cover the details as we did before.
#
# # Algorithm: Softmax Regression
#
# * __Type__: Supervised learning (multi-class classification)
# * __Model family__: Linear decision boundaries.
# * __Objective function__: Softmax loss, a special case of log-likelihood.
# * __Optimizer__: Gradient descent.
# * __Probabilistic interpretation__: Parametrized categorical distribution.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# <left><img width=25% src="img/cu_logo.svg"></left>
#
# # Part 7: Using Linear Models with scikit-learn
#
# We will quickly review the API of the scikit-learn for [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression).

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # [`LinearRegression`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression) as Simple Regression

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# In simple regression, we predict a target using a single feature or explanatory variable.
#
# Let's use the UCI Diabetes Dataset.
#
# Review:
# * __Input:__ For each patient, we have access to their BMI (single feature or explanatory variable) and an estimate of diabetes risk (from 0-400, our target).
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

# %% editable=true slideshow={"slide_type": ""} tags=["large-code"]
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.figsize": [8, 3], "figure.dpi": 125})

plt.scatter(diabetes_X_train, diabetes_y_train, color="black")
plt.xlabel("Body Mass Index (BMI)")
plt.ylabel("Diabetes Risk")

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# This is how we fit a `LinearRegression` estimator:

# %% editable=true slideshow={"slide_type": ""} tags=["large-code"]
from sklearn import linear_model
from sklearn.metrics import mean_squared_error

# Create linear regression object
regr = linear_model.LinearRegression()

# Train the model using the training sets
regr.fit(diabetes_X_train, diabetes_y_train.values)

# Make predictions on the training set
# diabetes_y_train_pred_bmi_only = regr.predict(diabetes_X_train)

# The coefficients
print(f"Slope (theta1): {regr.coef_[0]:.2f}")
print(f"Intercept (theta0): {regr.intercept_:.2f}")

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# **Question:** given these parameters, how does the *predictive model* look like?

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# Given parameters $\theta_1^*, \theta_0^*$, we define the *predictive model* as
# $$ f(x) = 37.38 \cdot x - 797.08, $$
# where again $x$ is the BMI, and $f(x)$ is the predicted diabetes risk score.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# **Question:** how do we use this predictive model on a new sample?
# $$ f(x) = 37.38 \cdot x - 797.08, $$

# %% editable=true slideshow={"slide_type": ""} tags=[]
diabetes_X.iloc[[10]]

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
# prediction for sample with ID 10:
# predicted_risk = 37.38 * 22.49 - 797.08
regr.coef_[0] * diabetes_X.iloc[10, 0] + regr.intercept_

# %% editable=true slideshow={"slide_type": ""} tags=[]
# if we use the trained model, the result is the same
regr.predict(diabetes_X.iloc[[10]])

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # [`LinearRegression`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html#sklearn.linear_model.LinearRegression) as Multiple Regression

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# In multiple regression, we predict a target using multiple features or explanatory variables.
#
# The model is similar as before, but here we have extra regression coefficients.
#
# Let's use the UCI Diabetes Dataset again.

# %% editable=true slideshow={"slide_type": "subslide"} tags=[]
# Load the entire diabetes dataset
diabetes = datasets.load_diabetes(as_frame=True)

# Load the diabetes dataset
diabetes_X, diabetes_y = diabetes.data, diabetes.target

# Print part of the dataset
pd.concat([diabetes_X, diabetes_y], axis=1).head()

# %% editable=true slideshow={"slide_type": "subslide"} tags=["large-code"]
# Collect 20 data points for training
diabetes_X_train = diabetes_X.iloc[-20:]
diabetes_y_train = diabetes_y.iloc[-20:]

# Create linear regression object
regr = linear_model.LinearRegression()

# Train the model using the training sets
regr.fit(diabetes_X_train, diabetes_y_train.values)

# Make predictions on the training set
# diabetes_y_train_pred = regr.predict(diabetes_X_train)

# The coefficients
print(f"Regression coefficients for all features (theta1+): {regr.coef_}")
print(f"Intercept (theta0): {regr.intercept_:.2f}")

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# Interpretation of the regression coefficients:
# * $\theta_0$ is the mean value of the target $y$ when all the features (or explanatory variables) are equal to zero.
# * $\theta_{j} (j \neq 0)$ is the mean change in $y$ when the $j$th feature increases by 1 unit and the other features are held constant.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * In the course, we use the asterisk to refer to "estimated values":
#   * $\theta_{1}^*$, for example, is our estimated regression coefficient for feature $1$, and it represents the *estimated* mean change in $y$ when the feature $1$ increases by 1 unit and the other features are held constant.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# **Question:** given these parameters, how does the *predictive model* look like?

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# Given parameters $\theta_0^*, \theta_1^*\ldots\theta_{10}^*$, we define the *predictive model* as
# $$ f(x) = -3.79 \cdot x_1 + 204.78 \cdot x_2 \ldots + 155.71, $$
# where $x_1$ is age, $x_2$ is sex, etc (same order as columns in `diabetes_X_train`) and $f(x)$ is the predicted diabetes risk score.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# **Question:** how do we use this predictive model on a new sample?

# %% editable=true slideshow={"slide_type": ""} tags=[]
diabetes_X.iloc[[10]]

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
# prediction for sample with ID 10:
(regr.coef_ @ diabetes_X.iloc[10]) + regr.intercept_

# %% editable=true slideshow={"slide_type": ""} tags=[]
# if we use the trained model, the result is the same
regr.predict(diabetes_X.iloc[[10]])

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Linear Models with a Statistical Perspective

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# So far, we approached these models from a **machine learning perspective**: we want to use features to predict targets.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# We can also approach them from a **statistical perspective**: we want to compute associations between individual features with the target, obtain a p-value for each coefficient, and confidence intervals.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# In **genome-wide association studies (GWAS)**, for example, we train a regression model to **compute an association** between a single nucleotide polymorphism (SNP) and a disease or trait.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# This is accomplished by training a *multiple regression model* where:
# * The *target* is either 1) a binary vector representing disease cases and controls (ones and zeros), 2) a numerical vector representing some trait (such as height).
# * The features are a SNP (a single point mutation in the genome) and different "covariates" used to control for potential confounders or effects we are not interested in, such as ancenstry, sex, age, etc.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# **Question:** if we are interested in using GWAS to detect genetic risk factors for a disease, what type of model would we use? what if the target is a trait like LDL cholesterol levels?

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# If your problem requires this **statistical perspective**, you would use the package [`statsmodels`](https://www.statsmodels.org/stable/index.html) in Python, not `scikit-learn` (more ML oriented).

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# The **hands-on exercise** contain code, examples and slides from the previous year, which are focused more on a **statistical perspective** of all these models.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Hypothesis testing for individual regression coefficients
#
# $H_0: \beta_i = 0$
#
# ($\beta_i$ here are our previous $\theta_i$)
#
# **Null hypothesis**: There is no linear association between the explanatory variable (or feature) $i$ and the outcome (or target) when the other explanatory variables are held constant.
#
# ---
#
# $H_1: \beta_i \neq 0$
#
# **Alternative hypothesis**: There is an association between the explanatory variable $i$ and the outcome when the other explanatory variables are held constant.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Linear Regression Assumptions
#
# * **Linearity**: The relationship between the mean response and the explanatory variables is linear in the explanatory variables.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * **About the errors**:
#    * The errors are assumed to follow a normal distribution.
#    * The errors have a mean of zero.
#    * The errors have constant variance (homoscedasticity or homogeneity of variance).
#    * The errors are independent of one another.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * **About explanatory variables:**
#    * The explanatory variables are nonrandom (fixed).
#    * The explanatory variables are not highly correlated with one another.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * **About observations:** All observations are equally reliable and have approximately equal role in determining the regression results in influencing conclusions.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Model Selection
#
# If we have several explanatory variables, there are many models we may potentially fit. How do we choose which one is best?

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# There is no best approach. In general, we want the simplest model that adequately explains the data, e.g., the most parsimonious model.
#
# Below we briefly mention some **stepwise variable selection methods**.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# # Backward Selection
#
# * Start with all variables and drop one variable at a time.
# * The variable with the largest p-value is considered for removal. The variable is removed if it is not significant, and a new model (excluding that variable) is fit.
# * Variables are removed in this way until all variables in the model are significant.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# # Forward Selection
#
# * Start with only an **intercept** in the model.
# * Look for the **first variable**: the most associated one with the response variable (via correlation analysis or simple regression). If this regression coefficient is significantly different from zero a search for a second variable is made.
# * The **next variable** selected is the most highly correlated with the residuals (i.e., the leftover variation not explained by the current model) from the model with the first explanatory variable. If this regression coefficient is significantly different from zero, a search for a third regression variable is made.
# * This process continues **until there are no additional variables** that are significantly different from zero.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # **Hands-on**: Regression Examples
#
# * Open file `lecture05-Python-hands_on-solved.ipynb` or `lecture05-R-hands_on-solved.ipynb` (R version, still in beta) and follow the instructions there.
# * These exercises also contain extra material, where the linear models discussed today are presented more from a statistical perspective.
# * They have code relevant for Assignment 2.

# %% editable=true slideshow={"slide_type": "skip"} tags=[]
