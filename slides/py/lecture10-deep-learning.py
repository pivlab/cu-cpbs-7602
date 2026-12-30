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
# # Lecture 10: Deep Learning
#
# __Milton Pividori__<br>Department of Biomedical Informatics<br>University of Colorado Anschutz Medical Campus

# %% editable=true slideshow={"slide_type": "skip"} tags=[]
import numpy as np; np.set_printoptions(precision=2)
import matplotlib.pyplot as plt; #plt.rcParams['figure.figsize'] = [12, 4]
plt.rcParams.update({ "figure.figsize": [8, 3], "figure.dpi": 125, "text.usetex": True, "font.family": "Helvetica" })
import pandas as pd; pd.options.display.float_format = "{:,.2f}".format
import warnings; warnings.filterwarnings('ignore')

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Announcements
#
# * This is my last lecture of the course.
# * This lecture is new and needs **feedback** (use form).

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * Tomorrow, there will be a guest lecture on **reproducibility** in science.
# * Please, in these last days of the course, use the feedback form for any comments on the second part of the course.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Agenda
#
# ### Part 1: An Artificial Neuron
# - Biological neurons and artificial neurons
# - Perceptron and logistic regression as neurons
#
# ### Part 2: Artificial Neural Networks
# - Neural network layers and composition
# - Implementing a simple neural network
#
# ### Part 3: What is Deep Learning?
# - Deep networks and representation learning
#
# ### Part 4: Convolutions and Pooling
# - Convolution operations, filters, pooling layers
#
# ### Part 5: Convolutional Neural Networks
# - CNN architectures and applications
#
# ### Hands-on Exercise
# - Practice with PyTorch, neural networks and CNNs

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Part 1: An Artificial Neuron
#
# Neural networks are machine learning algorithms inspired by the brain.
#
# We will start by defining building blocks for these algorithms, and draw connections to neuroscience.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Review: Binary Classification
#
# In supervised learning, we fit a model of the form
# $$ f : \mathcal{X} \to \mathcal{Y} $$
# that maps inputs $x \in \mathcal{X}$ to targets $y \in \mathcal{Y}$.

# %% [markdown] editable=true slideshow={"slide_type": "-"} tags=[]
# In classification, the space of targets $\mathcal{Y}$ is *discrete*. Classification is binary if $\mathcal{Y} = \{0,1\}$

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # A Biological Neuron
#
# In order to define an artificial neuron, let's look first at a biological one.
#
# <center>
# <img width=60% src="img/bio-neuron.png">
# </center>
#
# * Each neuron receives input signals from its dendrites
# * If input signals are strong enough, neuron fires output along its axon, which connects to the dendrites of other neurons.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # An Artificial Neuron: Example
#
# We can imitate this machinery using an idealized artificial neuron.
# * Dendrite $j$ gets signal $x_j$; modulates multiplicatively to $w_j \cdot x_j$.
# * The body of the neuron sums the modulated inputs: $\sum_{j=1}^d w_j \cdot x_j$.
# * These go into the activation function that produces an output.
# <center>
# <img width="55%" src="img/aneuron.jpeg">
# </center>

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # An Artificial Neuron: Notation
#
# A neuron is a model $f : \mathbb{R}^d \to \mathbb{R}$, with the following components:
# * Inputs $x_1,x_2,...,x_d$, denoted by a vector $x$.
# * Weight vector $w \in \mathbb{R}^d$ that modulates input $x$ as $w^\top x$.
# * An activation function $\sigma: \mathbb{R} \to \mathbb{R}$ that outputs $\sigma(w^\top x)$ based on the sum of modulated features $w^\top x$.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Perceptron
#
# If we use a step function as the activation function, we obtain the classic Perceptron model:
#
# $$ f(x) = 
# \begin{cases}
#   1 & \text{if $w^\top x>0$}, \\
#   0 & \text{otherwise}
# \end{cases}
# $$
#
# This models a neuron that fires if the inputs are sufficiently large, and doesn't otherwise.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# We can visualize the activation function of the Perceptron.

# %% editable=true slideshow={"slide_type": "-"} tags=[]
step_fn = lambda z: 1 if z > 0 else 0
z = np.linspace(-5, 5)
plt.plot(z, [step_fn(zi) for zi in z])
plt.xlabel('$x$'); plt.ylabel('$f(x)$');

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# The sigmoid activation function encodes the idea of a neuron firing if the inputs exceed a threshold, and makes the activation function "smooth".

# %% editable=true slideshow={"slide_type": "-"} tags=[]
sigma = 1/(1+np.exp(-z))
plt.plot(z, sigma)
plt.xlabel('$x$'); plt.ylabel('$f(x)$');

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Activation Functions
#
# There are many other activation functions that can be used. In practice, these two work better than the sigmoid:
# * Hyperbolic tangent (`tanh`): $\sigma(z) = \tanh(z)$
# * Rectified linear unit (`ReLU`): $\sigma(z) = \max(0, z)$
# <!-- * Leaky `ReLU`: $$\sigma(z) = \max(\alpha z, z),$$ where $\alpha$ is a small constant such as 0.1. -->
#
# We can easily visualize these.

# %% editable=true slideshow={"slide_type": "subslide"} tags=[]
plt.subplot(121)
plt.plot(z, np.tanh(z))
plt.xlabel('$x$'); plt.ylabel(r'${\rm tanh}(x)$');
plt.subplot(122)
plt.plot(z, np.maximum(z, 0));
plt.xlabel('$x$'); plt.ylabel(r'$\max(0, x)$');

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Logistic Regression as an Artificial Neuron
#
# Logistic regression is a model of the form
# $$ f(x) = \sigma(w^\top x) = \frac{1}{1 + \exp(-w^\top x)}, $$
# that can be interpreted as a neuron that uses the *sigmoid* as the activation function.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Classification Dataset: Iris Flowers
#
# To demonstrate classification algorithms, we are going to use the Iris flower dataset. 
#
# We are going to define an artificial neuron for the binary classification problem (class-0 vs the rest).

# %% editable=true slideshow={"slide_type": ""} tags=[]
# https://scikit-learn.org/stable/auto_examples/neighbors/plot_classification.html
from sklearn import datasets

iris = datasets.load_iris(as_frame=True)
iris_X, iris_y = iris.data, iris.target

# rename class two to class one
iris_y2 = iris_y.copy()
iris_y2[iris_y2==2] = 1

X = iris_X.to_numpy()[:,:2]
Y = iris_y2

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# This is a visualization of the dataset.

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Plot also the training points
p1 = plt.scatter(X[:,0], X[:,1], c=iris_y2, edgecolor='k', s=60, cmap=plt.cm.Paired)
plt.xlabel('Petal Length'); plt.ylabel('Petal Width')
plt.legend(handles=p1.legend_elements()[0], labels=['Setosa', 'Non-Setosa'], loc='lower right');


# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Below, we define neuron with a sigmoid activation function (and its gradient).

# %% editable=true slideshow={"slide_type": ""} tags=[]
def neuron(X, theta):
    activation_fn = lambda z: 1/(1+np.exp(-z))
    return activation_fn(X.dot(theta))

def gradient(theta, X, y):
    return np.mean((y - neuron(X, theta)) * X.T, axis=1)


# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# We can optimize it using gradient descent.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
threshold = 5e-5
step_size = 1e-1

theta, theta_prev, iter = np.zeros((3,)), np.ones((3,)), 0
iris_X['one'] = 1 # add a vector of ones for the bias
X_train = iris_X.iloc[:,[0,1,-1]].to_numpy()
y_train = iris_y2.to_numpy()

while np.linalg.norm(theta - theta_prev) > threshold:
    if iter % 50000 == 0:
        print('Iteration %d.' % iter)
    theta_prev = theta
    grad = gradient(theta, X_train, y_train)
    theta = theta_prev + step_size * grad
    iter += 1

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# This neuron learns a linear decision boundary that separates the data.

# %% editable=true slideshow={"slide_type": ""} tags=[]
# generate predictions over a grid:
xx, yy = np.meshgrid(np.arange(3.3, 8.9, 0.02), np.arange(1.0, 5.4, 0.02))
Z = neuron(np.c_[xx.ravel(), yy.ravel(), np.ones(xx.ravel().shape)], theta)
Z[Z<0.5] = 0
Z[Z>=0.5] = 1

# Put the result into a color plot
Z = Z.reshape(xx.shape)
plt.pcolormesh(xx, yy, Z, cmap=plt.cm.Paired)

# Plot also the training points
plt.scatter(X[:, 0], X[:, 1], c=Y, edgecolors='k', cmap=plt.cm.Paired)
plt.xlabel('Sepal length'); plt.ylabel('Sepal width');


# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Algorithm: Artificial Neuron
#
# * __Type__: Supervised learning (regression and classification).
# * __Model family__: Linear model followed by non-linear activation.
# * __Objective function__: Any differentiable objective.
# * __Optimizer__: Gradient descent.
# * __Special Cases__: Logistic regression, Perceptron

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Summary: Part 1
#
# * **Artificial neuron:** A computational model with inputs $x$, weights $w$, and activation function $\sigma(w^\top x)$
# * **Activation functions:** Transform weighted inputs; common choices include sigmoid, tanh, and ReLU
# * **Perceptron:** A binary classifier using a step function as activation
# * **Logistic regression as neuron:** Uses sigmoid activation for probabilistic classification
# * **Training:** Uses gradient descent to optimize weights and minimize error on training data

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# <left><img width=25% src="img/cu_logo.svg"></left>
# # Part 2: Artificial Neural Networks
#
# Let's now see how we can connect neurons into networks that form complex models that further mimic the brain.

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=[]
# # Review: Artificial Neuron
#
# We say that a neuron is a model $f : \mathbb{R}^d \to [0,1]$, with the following components:
# * Inputs $x_1,x_2,...,x_d$, denoted by a vector $x$.
# * Weight vector $w \in \mathbb{R}^d$ that modulates input $x$ as $w^\top x$.
# * An activation function $\sigma: \mathbb{R} \to \mathbb{R}$ that computes the output $\sigma(w^\top x)$ of the neuron based on the sum of modulated features $w^\top x$.

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=[]
# # Review: Logistic Regression as Neuron
#
# Logistic regression is a model of the form
# $$ f(x) = \sigma(\theta^\top x) = \frac{1}{1 + \exp(-\theta^\top x)}, $$
# that can be interpreted as a neuron that uses the *sigmoid* as the activation function.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Neural Networks: Intuition
#
# A neural network is a directed graph in which a node is a neuron that takes as input the outputs of the neurons that are connected to it.
# <center>
# <img src="img/net-intro.png">
# </center>
# Networks are typically organized in layers.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Neural Networks: Layers
#
# A layer $f : \mathbb{R}^d \to \mathbb{R}^p$ applies $p$ neurons in parallel to an input $x$.
#
# $$ f(x) = \begin{bmatrix}
# \sigma(w_1^\top x) \\
# \sigma(w_2^\top x) \\
# \vdots \\
# \sigma(w_p^\top x)
# \end{bmatrix}.
# $$
#
# The $w_k$ are weights if neuron $k$; we say $p$ is the *size* of the layer.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# The first output of the layer is a neuron with weights $w_1$:
# <center>
# <img src="img/layers-1.png" width=60%>
# </center>    

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# The second neuron has weights $w_2$:
# <center>
# <img src="img/layers-2.png" width=60%>
# </center>    

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# The third neuron has weights $w_3$:
# <center>
# <img src="img/layers-3.png" width=60%>
# </center>    
# The parameters of the layer are $w_1, w_2, w_3$.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# We can also combine weights into one $W$:
# <center>
# <img src="img/layers-4.png" width=60%>
# </center>    

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# We can combine the $w_k$ into one matrix $W$:
#
# $$f(x) = \sigma(W\cdot x) = \begin{bmatrix}
# \sigma(w_1^\top x) \\
# \sigma(w_2^\top x) \\
# \vdots \\
# \sigma(w_p^\top x)
# \end{bmatrix},
# $$
#
# where $\sigma(W\cdot x)_k = \sigma(w_k^\top x)$. <!--and $W_{kj} = (w_k)_j$. -->

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Neural Networks: Notation
#
# A neural network $f : \mathbb{R}^d \to \mathbb{R}$ is a composition of $L$ layers:
#
# $$ f(x) = f_L \circ f_{L-1} \circ \ldots f_l \circ \ldots f_1 (x). $$
#
# The notation $f \circ g(x)$ denotes the composition $f(g(x))$ of functions.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# We can visualize this graphically as follows.
#
# <center>
# <img src="img/layers-L.png" width=100%>
# </center>    

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Example of a Neural Network
#
# Let's implement a small two layer neural net with 3 hidden units.
#
# <center>
# <img src="img/nn-example.png" width=60%>
# </center>    

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# This implementation looks as follows.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
# a two layer network with logistic function as activation
class Net():
    def __init__(self, x_dim, W_dim):
        # weight matrix for layer 1
        self.W = np.random.normal(size=(x_dim, W_dim))
        # weight matrix for layer 2, also the output layer
        self.V = np.random.normal(size=(W_dim, 1))
        # activation function
        self.afunc = lambda x: 1/(1+np.exp(-x))
    
    def predict(self, x):
        # get output of the first layer
        l1 = self.afunc(np.matmul(x, self.W))
        # get output of the second layer, also the output layer
        out = self.afunc(np.matmul(l1, self.V))
        return out


# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# We won't cover this in this lecture, but this type of model is trained using gradient descent, and a particular algorithm called backpropagation.
#
# **Backpropagation** is an algorithm for efficiently computing the gradient of multi-layer neural network in order to train using gradient descent.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Types of Neural Network Layers
#
# Here are some possible types of neural network layers:
# * **Output layer:** normally has one neuron & special activation function
# * **Input layer:** normally, this is just the input vector $x$.
# * **Hidden layer:** Any layer between input and output.
# * **Dense layer:** A layer in which every input is connected to every neuron.
# * **Convolutional layer:** A layer in which the operation $w^\top x$ implements a mathematical [convolution](https://en.wikipedia.org/wiki/Convolution).
# * **Recurrent Layer:** A layer in which the output is connected back to the input.
# * **Attention Layer:** A layer that weights the output based on the input.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Algorithm: (Fully-Connected) Neural Network
#
# * __Type__: Supervised learning (regression and classification).
# * __Model family__: Compositions of layers of artificial neurons.
# * __Objective function__: Any differentiable objective.
# * __Optimizer__: Gradient descent.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Pros and Cons of Neural Nets
#
# Neural networks are very powerful models.
# * They are flexible, and can approximate any function.
# * They work well over unstructured inputs like audio or images.
# * They can achieve state-of-the-art performance.
#
# They also have important drawbacks.
# * They can also be slow and hard to train.
# * Large networks require a lot of data.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Summary: Part 2
#
# * **Neural network layer:** Applies multiple neurons in parallel to produce a vector output
# * **Neural network:** Composition of layers $f(x) = f_L \circ f_{L-1} \circ \ldots \circ f_1(x)$
# * **Layer types:** Dense (fully-connected), convolutional, recurrent, attention, and others
# * **Backpropagation:** Algorithm for efficiently computing gradients to train multi-layer networks
# * **Flexibility vs complexity:** Networks can approximate any function but require significant data and computation

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# <left><img width=25% src="img/cu_logo.svg"></left>
#
# # Part 3: What is Deep Learning?
#
# Deep learning is a subfield of machine learning closely tied to neural networks.
#
# Let's find out what deep learning is, and then we will quickly review some deep learning algorithms.

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=[]
# # Review: Neural Networks
#
# A (fully connected) neural network is a model $f : \mathbb{R}^d \to \mathbb{R}$ that consists of a composition of $L$ neural network layers:
# $$ f(x) = f_L \circ f_{L-1} \circ \ldots f_1 (x). $$
# Each layer $l$ is the application of $p_l$ neurons to the input of the layer.
#
# The notation $f \circ g(x)$ denotes the composition $f(g(x))$ of functions

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Review: Neural Networks
#
# A (fully connected) neural network is a model $f : \mathbb{R}^d \to \mathbb{R}$ that consists of a composition of $L$ neural network layers:
#
# <img src="img/layers-L.png" width=100%>

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # What is Deep Learning?
#
# Deep learning is a modern evolution of the field of artificial neural networks that is defined by three key features:
# * Neural networks with a very large depth (up to 100's of layers)
# * Large unstructured datasets, especially images, text, and audio
# * The use of modern computational resources, like GPUs
#

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Expressivity of Deep Models
#
# Deep neural networks are very powerful models in part because they can represent well complex mappings between $x$ and $y$.
# * Shallow networks can represent any function, but need very large hidden layers.
# * Deep networks can represent very complex $\mathcal{X} \to \mathcal{Y}$ mappings with fewer parameters.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# In practice, deep neural networks can learn very complex mappings such as $\text{image} \to \text{text description}$ that other algorithms cannot.
#
# <img src="img/image_captioning.jpeg">

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Representation Learning
#
# How does a deep neural network use its representational power?
# * The sequential layers can learn to represent data at an increasing level of abstraction
# * This can also be interpreted as learning: each layer maps input to a more abstract feature space that is *learned* from data.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# This is an example of representations that a deep neural network learns from data.
# <center>
# <img src="img/levels.png">
# </center>    

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Scaling to Large Datasets
#
# Deep neural nets also scale to very large datasets (figure by Andrew Ng).
#
# <center>
# <img width="40%" src="img/dl_data_curve.png">
# </center>    
#
# Classical algorithms like linear regression saturate after a certain dataset size. Deep learning models keep improving as we add more data.

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# # Computational Scalability
#
# Deep learning datasets benefit from large datasets because they can easily use specialized computational hardware.
# * Neural networks mostly implement linear algebra, and benefit from hardware acceleration.
# * Today, they are trained on graphical processing units (GPUs), or even more specialized hardware.

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# # Connections to Neuroscience
#
# As artificial neurons are designed to mimic the biological ones, deep neural networks have strong connections with biological neural systems. 
#
# <!-- One of the most interesting ones is the visual processing network in brains. -->

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# There is ample evidence that deep neural networks perform computation very similar to that of the visual cortex ([Kravitz el al](https://plos.figshare.com/articles/_Hierarchical_representations_along_the_ventral_visual_pathway_/811315).).
# <center>
# <img width="60%" src="img/cnns/hierarchy.jpg">
# </center>    

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Successes of Deep Learning
#
# Deep learning has been a major breakthrough in machine learning in the last decade.
# * It has dramatically improved common technologies like speech recognition or machine translation.
# * It has enabled new generative technologies that captured the popular imagination.

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# These images were generated by a deep generative model from a short text prompt:
# <center>
# <img src="img/midjourney-example.png">
# </center>
#
# e.g., "*kneeling cat knight, portrait, finely detailed armor, intricate design, silver, silk, cinematic lighting, 4k, --ar 9:16  --beta --upbeta*"

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# <center>
# <img src="img/stable-diffusion-example.png">
# </center>
#
# "*A digital illustration of a steampunk flying machine in the sky with cogs and mechanisms, 4k, detailed, trending in artstation, fantasy vivid colors*"

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# # Image and video generation
# From [Meta's movie gen](https://ai.meta.com/research/movie-gen/) (Oct 2024).
#
# <video width=70% class="_abv1 _9rzn _9zei hoverZoomLink" autoplay="1" muted="1" loop="1" poster="https://scontent-iad3-1.xx.fbcdn.net/v/t15.5256-10/461972268_1226433718565869_252869804899678048_n.jpg?_nc_cat=110&amp;ccb=1-7&amp;_nc_sid=282d23&amp;_nc_ohc=ojNEx_e_EPsQ7kNvgHHMaGw&amp;_nc_zt=23&amp;_nc_ht=scontent-iad3-1.xx&amp;_nc_gid=AjpzjDAzmWvepXY7MFQVj4t&amp;oh=00_AYCOKoJ64hLhFwmICRD_d-t3NTHyTyCYSVVyMJxabLEDAQ&amp;oe=67308033" data-src="https://video-iad3-2.xx.fbcdn.net/o1/v/t2/f2/m69/AQOGoRNNttaiv6GurKZSTJInN2JKv-I_KDeLmKlP0ezuMNoFSnPj2w_UKfMrU7TJ6OuhC5bYmfjbOwcXXRMldykb.mp4?efg=eyJ4cHZfYXNzZXRfaWQiOjExMTQ5OTU4MDM0NzQxMTYsInZlbmNvZGVfdGFnIjoieHB2X3Byb2dyZXNzaXZlLkZBQ0VCT09LLi5DM2UuMTkwNC5kYXNoX2gyNjQtYmFzaWMtZ2VuMl8xMDgwcCJ9&amp;_nc_ht=video-iad3-2.xx.fbcdn.net&amp;_nc_cat=100&amp;strext=1&amp;vs=e80174fdc4ae0f5&amp;_nc_vs=HBkcFQIYOnBhc3N0aHJvdWdoX2V2ZXJzdG9yZS9HSXJYaHh1aUozMHNGNXdFQU1KN0xWSkVncXAzYnY0R0FBQUYVAALIAQAoABgAGwKIB3VzZV9vaWwBMRJwcm9ncmVzc2l2ZV9yZWNpcGUBMRUAACaIo9aMpoX7AxUCKANDM2UsF0AlVP3ztkWiGBpkYXNoX2gyNjQtYmFzaWMtZ2VuMl8xMDgwcBEAdQIA&amp;ccb=9-4&amp;oh=00_AYDXFP37ZCW0XYN-V76Cc4CudZYNLSxMGZonrmg4d0Ti9g&amp;oe=672C695B&amp;_nc_sid=1d576d" controlslist="nodownload" id="u_0_3p_tO" playsinline="" src="https://video-iad3-2.xx.fbcdn.net/o1/v/t2/f2/m69/AQOGoRNNttaiv6GurKZSTJInN2JKv-I_KDeLmKlP0ezuMNoFSnPj2w_UKfMrU7TJ6OuhC5bYmfjbOwcXXRMldykb.mp4?efg=eyJ4cHZfYXNzZXRfaWQiOjExMTQ5OTU4MDM0NzQxMTYsInZlbmNvZGVfdGFnIjoieHB2X3Byb2dyZXNzaXZlLkZBQ0VCT09LLi5DM2UuMTkwNC5kYXNoX2gyNjQtYmFzaWMtZ2VuMl8xMDgwcCJ9&amp;_nc_ht=video-iad3-2.xx.fbcdn.net&amp;_nc_cat=100&amp;strext=1&amp;vs=e80174fdc4ae0f5&amp;_nc_vs=HBkcFQIYOnBhc3N0aHJvdWdoX2V2ZXJzdG9yZS9HSXJYaHh1aUozMHNGNXdFQU1KN0xWSkVncXAzYnY0R0FBQUYVAALIAQAoABgAGwKIB3VzZV9vaWwBMRJwcm9ncmVzc2l2ZV9yZWNpcGUBMRUAACaIo9aMpoX7AxUCKANDM2UsF0AlVP3ztkWiGBpkYXNoX2gyNjQtYmFzaWMtZ2VuMl8xMDgwcBEAdQIA&amp;ccb=9-4&amp;oh=00_AYDXFP37ZCW0XYN-V76Cc4CudZYNLSxMGZonrmg4d0Ti9g&amp;oe=672C695B&amp;_nc_sid=1d576d"></video><br/>
# Text input summary: A girl is running across a beach and holding a kite. She's wearing jean shorts and a yellow t-shirt. The sun is shining down.

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# <video width='70%' class="_abv1 _9rzn _9zei _9zeh hoverZoomLink" autoplay="1" muted="1" loop="1" poster="https://scontent-iad3-1.xx.fbcdn.net/v/t15.5256-10/461954308_1731087894387759_2792891117712570410_n.jpg?_nc_cat=101&amp;ccb=1-7&amp;_nc_sid=282d23&amp;_nc_ohc=bHWvPXtx9o4Q7kNvgFg30lb&amp;_nc_zt=23&amp;_nc_ht=scontent-iad3-1.xx&amp;_nc_gid=AvNj_BXp_HztDetMawL7MQA&amp;oh=00_AYDluJXl4OLdmyNxJEHEFa_S3Wm0HgTXaPi2hJcK1ywVrw&amp;oe=6731B421" data-src="https://video-iad3-1.xx.fbcdn.net/o1/v/t2/f2/m69/AQNqaqS1K8y127TjMDSqVQFKxytdhtS2LIigdvwG1m1B7PSQ9MVJzbHUsmJ2r6NlDo5676AovslXGGRsFDAJof5C.mp4?efg=eyJ4cHZfYXNzZXRfaWQiOjEzNTgyOTEzMTE3OTY5MDksInZlbmNvZGVfdGFnIjoieHB2X3Byb2dyZXNzaXZlLkZBQ0VCT09LLi5DMy4xOTA0LmRhc2hfaDI2NC1iYXNpYy1nZW4yXzEwODBwIn0&amp;_nc_ht=video-iad3-1.xx.fbcdn.net&amp;_nc_cat=111&amp;strext=1&amp;vs=99c2b3e35bc5555e&amp;_nc_vs=HBkcFQIYOnBhc3N0aHJvdWdoX2V2ZXJzdG9yZS9HRDJXaGh1dnRfdkR1LUlGQUVtaGluWFFFWHNaYnY0R0FBQUYVAALIAQAoABgAGwKIB3VzZV9vaWwBMRJwcm9ncmVzc2l2ZV9yZWNpcGUBMRUAACbaiqHy-tbpBBUCKAJDMywXQCVU_fO2RaIYGmRhc2hfaDI2NC1iYXNpYy1nZW4yXzEwODBwEQB1AgA&amp;ccb=9-4&amp;oh=00_AYDwJMKfmren7spc_JdCEyHGWDUNC2qa6MVIMjQH73sgew&amp;oe=672DA192&amp;_nc_sid=1d576d" controlslist="nodownload" id="u_0_2l_+A" playsinline="" src="https://video-iad3-1.xx.fbcdn.net/o1/v/t2/f2/m69/AQNqaqS1K8y127TjMDSqVQFKxytdhtS2LIigdvwG1m1B7PSQ9MVJzbHUsmJ2r6NlDo5676AovslXGGRsFDAJof5C.mp4?efg=eyJ4cHZfYXNzZXRfaWQiOjEzNTgyOTEzMTE3OTY5MDksInZlbmNvZGVfdGFnIjoieHB2X3Byb2dyZXNzaXZlLkZBQ0VCT09LLi5DMy4xOTA0LmRhc2hfaDI2NC1iYXNpYy1nZW4yXzEwODBwIn0&amp;_nc_ht=video-iad3-1.xx.fbcdn.net&amp;_nc_cat=111&amp;strext=1&amp;vs=99c2b3e35bc5555e&amp;_nc_vs=HBkcFQIYOnBhc3N0aHJvdWdoX2V2ZXJzdG9yZS9HRDJXaGh1dnRfdkR1LUlGQUVtaGluWFFFWHNaYnY0R0FBQUYVAALIAQAoABgAGwKIB3VzZV9vaWwBMRJwcm9ncmVzc2l2ZV9yZWNpcGUBMRUAACbaiqHy-tbpBBUCKAJDMywXQCVU_fO2RaIYGmRhc2hfaDI2NC1iYXNpYy1nZW4yXzEwODBwEQB1AgA&amp;ccb=9-4&amp;oh=00_AYDwJMKfmren7spc_JdCEyHGWDUNC2qa6MVIMjQH73sgew&amp;oe=672DA192&amp;_nc_sid=1d576d"></video>
#
# Text input summary: The camera is behind a man. The man is shirtless, wearing a green cloth around his waist. He is barefoot. With a fiery object in each hand, he creates wide circular motions. A calm sea is in the background. The atmosphere is mesmerizing, with the fire dance.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Pros and Cons of Deep Neural Networks
#
# Deep neural nets (DNNs) are among the most powerful ML models.
# * DNNs set a new state-of-the-art in many application areas.
# * They can be combined with many algorithms (supervised, unsupervised), and significantly improve them.
# * Many specialized software (i.e., PyTorch, Tensorflow) and hardware (i.e., NVIDIA DGX Spark) platforms for DNNs.
#
# However, DNNs can be slow and hard to train and require a lot of data.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Summary: Part 3
#
# * **Deep learning:** Modern neural networks with very large depth (100s of layers), trained on large unstructured datasets using GPUs
# * **Expressivity:** Deep networks represent complex mappings with fewer parameters than shallow networks
# * **Representation learning:** Sequential layers learn increasingly abstract features from data
# * **Scaling:** Deep learning continues to improve with more data, unlike classical algorithms that saturate
# * **Successes:** State-of-the-art in speech recognition, machine translation, image generation, and many other domains

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# # Challenges of Deep Learning
#
# Deep learning is powerful, but it can be challenging to apply it to real-world problems.
#
# * Training with deep networks faces the vanishing gradients problem.
#
#   Possible solutions will be to use normalization (BatchNorm and variants), skip connections (ResNet), etc.

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
#
# * Deep neural networks are prone to overfitting.
#
#   We need proper regularization, data augmentation, and close monitoring of the training process.

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
#
# * Requires a massive amount of data
#
#   Training from scratch with limited data is difficult. Consider transfer learning from pre-trained models.

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# Next we are going to look into a particular type of deep neural networks that is widely used for static data such as images: Convolutional Neural Networks (CNN).
#
# But first we need to review the foundational operations of CNNs: Convolutions and Pooling.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# <left><img width=25% src="img/cu_logo.svg"></left>
#
# # Part 4: Convolutions and Pooling
#
# These basic operations are the building blocks of modern convolutional neural networks. 

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=[]
# # Review: What is Deep Learning?
#
# In a nutshell, deep learning is a modern evolution of the field of artificial neural networks that emphasizes:
# * Very deep neural networks
# * Large unstructured datasets, especially images, text, and audio
# * Modern computational resources, like GPUs

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# # Convolutional Neural Networks
#
# Our goal will be to introduce a modern and very powerful deep neural network architecture: the convolutional neural network (CNN).
# * CNNs are state-of-the-art across image processing tasks
# * They are loosely motivated by the structure of the visual cortex
# * They are based on two operations: convolution and pooling
#
# Convolutions show up as pieces in much larger systems, such as [MovieGen](https://ai.meta.com/research/publications/movie-gen-a-cast-of-media-foundation-models/):
#
# <img src='img/moviegen-conv.png' width=70%></img>

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Motivation: Edge Detection
#
# Consider the problem of detecting edges in an image.
# <center><img width=100% src="img/edge_detection.png"></center>
# This can be useful for detecting or classifying objects in a scene.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# # Convolution: Intuition
#
# Here, we convolve a 1x3 *filter* with a 1x13 *signal* to obtain an *activation map*.
# <!-- <center><img width=38% src="img/convolution-2d-example.gif"></center> -->
# <center>
# <!-- <img src="img/cnns/2dconv.gif"> --> 
# <center><img width=70% src="img/1d_conv_animated.gif"></center>    
# </center>  
# An activation map contains dot products between the filter and the signal.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Convolution: Definition
#
# Let $f \in \mathbb{R}^p$ and $x \in \mathbb{R}^d$ be two vectors, called the *filter* (or *kernel*) and the *signal* respectively. Typically, $p < d$.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# In deep learning, a convolution $(f * x ) \in \mathbb{R}^d$ is typically defined as
# \begin{align}
# (f * x ) [i] & = \underbrace{\sum_{j=1}^{p} f[j] x[i+j]}_\text{dot product of $f$ with part of $g$}
# = x[i:i+p]^\top f
# \end{align}
# where $x[j] = 0$ when $j \leq 0$ or $j>d$.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# * We may think of the convolution $$\sum_{j=1}^{p} f[j] x[i+j]$$ as a "local" dot product of `f` with `x[i:i+p]` (the subsequence of $x$ that starts at position $i$).

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# * $(f * x ) [i]$ is large when $f$ is similar to $x$ at $i$ and small otherwise. It measures the extent to which $f$ is "found" in $x$ at $i$.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# This is best understood via a picture (credit: [Brandon Rohrer](https://e2eml.school/convolution_one_d.html))
# <center><img width=70% src="img/1d_conv_animated.gif"></center> 
#
# Notice how the output has large values at locations where the dot product between the kernel and the signal is large.

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# On a small technical note, what we have defined is called the cross-correlation in mathematics.
#
# The convolution is technically defined as $\sum_{j=1}^{p} f[j] x[i-j]$, but in deep learning both formulas effectively give the same results and the cross-correlation is used in practice (and is called "convolution").

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# We can implement a convolution in Python as follows.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
# A naive (*slow*) implementation of convolution with loops, don't use this in practice!
def conv_naive(f, x):
    P = len(f)
    D = len(x)
    result = [0]*D
    for d in range(D):
        for p in range(P):
            if d-p>=0 and d-p<D:
                result[d] += f[p]*x[d-p]
    return result[P-1:] #only return valid results
                
# numpy also provides convolution function np.convolve(f,g,'valid')


# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Example: Edge Detection
#
# To gain more intuition about convolution, let's look at an example in 1D.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# We start by defining a filter and a signal as numpy arrays.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
import numpy as np

# create filter
f = np.array([-1.,1.])

# create signal
x = np.ones(30)
x[5:8] = 0
x[15:18] = 0

# create convolution
conv_result = conv_naive(f,x)

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Here, the signal has "jumps" or "edges" between 0 and 1 at a few locations.
#
# The filter equals $\pm1$ at these edges, and zero everywhere else. If $x$ was an audio signal, then $f$ would detect boundaries between silence.

# %% editable=true slideshow={"slide_type": "fragment"} tags=["medium-code"]
import matplotlib.pyplot as plt
plt.rcParams['figure.figsize'] = [8, 4]

ax1 = plt.subplot(221)
ax1.stem(range(len(f)), f)
ax1.set_title('Filter f')
ax1.set_xticks([0,1])
ax2 = plt.subplot(222)
ax2.stem(range(len(x)), x)
ax2.set_title('Signal x')
ax3 = plt.subplot(212)
ax3.stem(range(len(conv_result)), conv_result)
ax3.set_title('Convolution f * x', y=-0.5)

plt.show()

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# # Example: Smoothing
#
# Another application of convolutions is to smooth the signal $x$.

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# We again define a filter and a signal as numpy arrays.

# %% editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# create signal
x = np.ones(30)
x[5:8] = 0
x[15:18] = 0

# create filter
f = np.sin(np.linspace(0.1,np.pi,10))
f /= f.sum()

# create convolution
conv_result = conv_naive(f,x)

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# The filter $f$ is a "mini bell curve". When applied to the same signal, it smooths-out the "kinks".

# %% editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
ax1 = plt.subplot(221)
ax1.stem(range(len(f)), f, use_line_collection=True)
ax1.set_title('f')
ax2 = plt.subplot(222)
ax2.stem(range(len(x)), x, use_line_collection=True)
ax2.set_title('x')
ax3 = plt.subplot(212)
ax3.stem(range(len(conv_result)), conv_result, use_line_collection=True)
ax3.set_title('f * x', y=-0.5)

plt.show()

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# # What Are Convolutions Doing?
#
# The convolution applies the filter $f$ onto the signal $x$. 
# * This can change the behavior of $x$ (e.g., smoothing it out).
# * Or it can extract useful characteristics from $x$ (e.g., edge detection, or when does the signal changes drastically).
#
# We can use convolutions in machine learning models to *learn* the filters.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Convolutions in 2D
#
# Convolutions can be extended to 2D by expanding dimensions of $f$ and $x$. 
# <center> 
# <img src="img/2dconv.gif">
# </center>    
# In this example, $f$ is a 3x3 array (gray area). $x$ is a 5x5 array (blue area). The result of the convolution is the top green area.

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# **Question:** What do you think are the learnable parameters in this example?

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# In the context of neural networks, $f$ are learnable weights, $x$ are inputs from previous layers. 
# * The signal $x$ can be an image.
# * The filter $f$ can be a "feature" of the image, like an edge or a more complex object.
#
# The results of applying the convolution are fed to the next layer.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Example: Edge Detection in 2D
#
# Let's revisit our edge detection example, but this time the signal $x$ will be a 2D image.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# We will use two filters, each of which is defined below. We will also load an image as the signal $x$.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
from scipy import misc

# define the filters
sobel_x = np.array([[1,0,-1],[2,0,-2],[1,0,-1]])
sobel_y = np.array([[1,2,1],[0,0,0],[-1,-2,-1]])

# load and visualize the "signal"
img = misc.ascent()
plt.imshow(img, cmap='gray')

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Let's look at the filters:

# %% editable=true slideshow={"slide_type": ""} tags=[]
sobel_x

# %% editable=true slideshow={"slide_type": ""} tags=[]
sobel_y

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# We can now convolve and visualize the filters with the image.
#
# The result is an activation map with high activation around horizontal and vertical edges -- parts of the image where it changes from light to dark.

# %% editable=true slideshow={"slide_type": "fragment"} tags=[]
from scipy import signal

# create the convolution with each filter
grad_x = signal.convolve2d(img, sobel_x, boundary='symm', mode='same')
grad_y = signal.convolve2d(img, sobel_y, boundary='symm', mode='same')

# visualize the convolution
fig, (ax_orig, ax_x, ax_y) = plt.subplots(1, 3, figsize=(15, 15))
ax_orig.imshow(img, cmap='gray')
ax_orig.set_title('Original')
ax_orig.set_axis_off()
ax_x.imshow(np.absolute(grad_x), cmap='gray')
ax_x.set_title('Vertical Edges')
ax_x.set_axis_off()
ax_y.imshow(np.absolute(grad_y), cmap='gray')
ax_y.set_title('Horizontal Edges')
ax_y.set_axis_off()

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# # Understanding 2D Convolutions on Images
#
# Inputs to convolutional 2d layer have a "depth" dimension (e.g., color channels in an image or stacked activation maps; image by [Google](https://codelabs.developers.google.com/codelabs/cloud-tensorflow-mnist#0)).
# <center>
# <img src="img/conv_rgb.gif" width="650"> 
# </center>    
# Filters then also have "depth" and we do a dot product across all channels.

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=[]
# # Review: Neural Network Layers
#
# A neural network layer is a model $f : \mathbb{R}^d \to \mathbb{R}^p$ that applies $p$ neurons in parallel to an input $x$.
# $$f(x) = \sigma(W\cdot x) = \begin{bmatrix}
# \sigma(w_1^\top x) \\
# \sigma(w_2^\top x) \\
# \vdots \\
# \sigma(w_p^\top x)
# \end{bmatrix},
# $$
# where each $w_k$ is the vector of weights for the $k$-th neuron and $W_{kj} = (w_k)_j$. We refer to $p$ as the *size* of the layer.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Convolutional Layers
#
# A convolution layer is a model $f : \mathbb{R}^d \to \mathbb{R}^p$ that applies $p$ convolutions in parallel to an input $x$.
# $$f(x) = \text{conv}(W, x) = \begin{bmatrix}
# \text{conv}(w_1, x) \\
# \text{conv}(w_2, x) \\
# \vdots \\
# \text{conv}(w_p, x) \\
# \end{bmatrix},
# $$
# where each weight $w_k$ is the __filter__ of the $k$-th convolution.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# A convolutional layer outputs an activation map for each of its filters.
# <center> 
# <img src="img/conv_blocks.gif" width="1000">
# </center>    
# The activation maps are typically stacked along the depth dimension.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# This image illustrates a full convolutional layer.
#
# <center>
# <img src="https://animatedai.github.io/media/convolution-animation-3x3-kernel.gif" width="1000">
# </center>    

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# In this example, the first convolution filter in the conv layer produces the first activation map.
# <center>
# <img src="img/cnns/cnn-filters1.png" width="800">
# </center>    

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# A different filter produces a different activation map.
# <center>
# <img src="img/cnns/cnn-filters2.png" width="800">
# </center>    

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# Each filter produces its own activation map.
# <center>
# <img src="img/cnns/cnn-filters4.png" width="800">
# </center>   

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# All activation maps in the same conv layer are concatenated together to form the final multi-channel output: 
# <center>
# <img src="img/cnns/cnn-filters-all.png" width="800">
# </center>    

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# A convolutional [layer](https://iq.opengenus.org/terms-used-in-neural-networks/) can be thought of transforming an input 2d tensor (size `w1 x h1 x d1`) into another one (size `w2 x h2 x d2`).
# <center>
# <img src="img/conv_tensor_to_tensor.gif" width="800">
# </center>    

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# A convolutional layer can also have a __stride__.
#
# <center>
# <img src="https://animatedai.github.io/media/convolution-animation-3x3-kernel-stride-2.gif" width="1000">
# </center>   
#
# This yields a "narrower" output tensor.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Attributes of Convolutional Layers
#
# The most important attributes of a convolutional layer are:
# * **# input channels**: the number of feature maps from input.
# * **# output channels**: the number of feature maps for output, this is also the number of convolutional filters in this layer.
# * **kernel_size**: size of the convolution filters.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Pooling
#
# Pooling is an operation often added after a convolution layer. It is [applied](https://mlnotebook.github.io/post/CNN1/) to each activation map separately and reduces the spatial size of its input. 
# <center> 
# <img src="img/conv_pooling.gif" width="600">
# </center>

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# **Max Pooling**: for each region in the input, return the max value. This is the most common type.
# <center> 
# <img src="img/pooling.jpg" width="700">
# </center>
#
# **Average Pooling**: for each region in the input, return the average value. 
#

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# # Pooling Layers
#
# A pooling layer is a model $f : \mathbb{R}^d \to \mathbb{R}^p$ that applies pooling operations to an input $x$.
# $$f(x) = \text{pooling}(x)
# $$
# where $\text{pooling}$ is a pre-defined operation applied over the input $x$.
#
# Pooling layer does not have learnable weights.
#

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Purpose of Pooling
#
# * Simplifies the pooling window: the exact location of the relevant feature is not critical. This improves feature detection.
#
# * When used together with convolutions, pooling reduces spatial size of feature maps to capture more abstract representations.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # When to Use Convolutions and Pooling?
#
# Convolutions work best on inputs containing "attributes" that are interesting, but whose location in the input is not important.
# * Images: when classifying cats, a cat can be anywhere on the image
# * Audio: "hey google" can be said at any point in time

# %% [markdown] editable=true slideshow={"slide_type": "fragment"} tags=[]
# Images are by nature good examples of this assumption. Convolution layers can learn similar functions as fully connected layers, but with much smaller parameters.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Summary: Part 4
#
# * **Convolution:** Applies a filter to a signal; $(f * x)[i] = \sum_j f[j] x[i+j]$, producing activation maps
# * **Applications:** Edge detection, smoothing, and feature extraction from signals
# * **Convolutional layer:** Applies multiple filters in parallel; learnable weights are the filter values
# * **Pooling:** Reduces spatial dimensions; max pooling returns maximum, average pooling returns mean
# * **Location invariance:** Convolutions work well when feature location doesn't matter (e.g., images, audio)

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# <left><img width=25% src="img/cu_logo.svg"></left>
#
# # Part 5: Convolutional Neural Networks
#
# Convolutional neural networks use convolutional layers to process signals such as images, audio, and even text.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Review: Convolution
#
# Convolutions apply a filter $f$ (gray) over a signal $x$ (blue). The output is an activation map (green).
#
# <img src="img/2dconv.gif"> 
# <!-- <sub><sup>https://towardsdatascience.com/types-of-convolutions-in-deep-learning-717013397f4d</sup></sub> -->
#

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Review: Pooling
#
# Pooling is a common operation to be added after a convolution layer. It is applied to each activation map separately and reduces the spatial size of its input. 
#
# <center>
# <img src="img/pooling.jpg" width="700">
# </center>

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Convolutional Neural Networks
#
# A convolutional neural network (CNN) is a model $f : \mathbb{R} \to \mathbb{R}$ that consists of a composition of $L$ neural network layers that contain convolutions:
# $$ f(x) = f_L \circ f_{L-1} \circ \ldots f_1 (x). $$
#
# The final $f_L$ is often a fully connected output layer of size one.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Typically, CNNs are made of consecutive convolution + activation + pooling layers that form into blocks.
#
#
# <img src="img/cnn.png" width="400">
#
#
# There are a few famous examples, such as LeNet (MNIST Digits Recognition), AlexNet, ImageNet.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=["internal-remove"]
# # LeNet for MNIST Digits Recognition
#
# LeNet successfully used CNNs for digit recognition [LeCun, Bottou, Bengio, Haffner 1998].
# <img src="img/cnns/lenet.png">
#

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=["internal-remove"]
# * LeNet contains multiple convolutional and max-pooling (called subsampling in the original paper) layers and a fully connected MLP in the end.
# * Given an image of a hand-written digit, LeNet predicts it to be one of the 10 classes (0-9).
# * This work inspired many subsequent CNN architectures.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=["internal-remove"]
# # AlexNet and ImageNet
#
# ImageNet classification with deep convolutional neural networks [Krizhevsky, Sutskever, Hinton 2012]
#
# <img src="img/alexnet.png">

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# * AlexNet contains multiple convolutional layers followed by max pooling. The prediction is 1000 dimensional because that is the number of classes in the ImageNet classification task.
#
# * Note that in the original implementation the image is separated into two parts that are in two different GPUs due to hardware limits.
#
# <!-- * AlexNet is one of the first CNN implementations that provides highly-optimized GPU implementation of 2D convolution and other operations. -->

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=["internal-remove"]
# Starting from AlexNet, the performance of image classification on ImageNet has entered a new era:
#
# <img src="img/cnns/imagenet.png">
# <sub><sup>http://sqlml.azurewebsites.net/2017/09/12/convolutional-neural-network/</sup></sub>
#
# Convolutional neural networks with deeper layers (and other tricks) have already exceeded **human performance** on such tasks.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Algorithm: Convolutional Neural Network
#
# * __Type__: Supervised learning (regression and classification).
# * __Model family__: Compositions of convolutional, pooling and other types of layers.
# * __Objective function__: Any differentiable objective.
# * __Optimizer__: Gradient descent.

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# # CNNs and Feature Learning
#
# Before neural networks, computer vision algorithms used hand-crafted features to extract information from raw image inputs.
#
# Designing such features is hard and most importantly they might not be optimal for a particular task. 

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# One set of features that used to be popular was the Scale-Invariant Feature Transform (SIFT).
#
# <center>
# <img src="img/cnns/sift.jpg">
# </center>    
# <sub><sup>https://www.vlfeat.org/overview/sift.html</sup></sub>

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# Another common set of features was the the Histogram of Oriented Gradients (HOG).
# <center>
# <img src="img/cnns/hog.jpg">
# </center>
# <sub><sup>https://sarthakahuja.org/public/docs/report_ped_detection.pdf</sup></sub>

# %% [markdown] editable=true slideshow={"slide_type": "skip"} tags=["internal-remove"]
# By using CNNs, we now can extract features from input images at different level of abstraction, without the need of designing hand-craft features.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# # Visualizing CNN Internals
#
# CNNs can be seen as extracting features at low-, mid-, and high-levels of abstraction that are relevant to corresponding visual concepts.
#
# Below, we reproduce feature visualization from the paper Visualizing and Understanding Convolutional Networks [Zeiler, Fergus 2013].

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# For a convolutional network with 
#
# $$ \text{Input} \rightarrow \text{Conv Layer1} \rightarrow \text{Conv Layer2} \rightarrow \cdots \rightarrow \text{Conv Layer5} \rightarrow  \cdots \rightarrow \text{Output,}$$
#
# we can visualize what each layer is doing by finding the image patch with highest activation responses.

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Layer 1 focuses on colored edges and blobs.
# <center>
# <img src="img/layer1.png"> 
# </center>    

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Layers 2-3 focus on object parts, such as the wheels of a car, or the beak of a bird.
#
# <img src="img/layer2.png">

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# <img src="img/layer3.png">

# %% [markdown] editable=true slideshow={"slide_type": "subslide"} tags=[]
# Layers 4-5 focus on object parts and even entire objects.
#
# <img src="img/layer45.png">

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Pros and Cons of CNNs
#
# CNNs are powerful tools because they encode visual information efficiently.
# * CNNs are now used as universal visual feature extractors. It is common to use ImageNet pretrained CNNs.
# * They serve as building blocks in ML pipelines and can work with other types of networks such as a recurrent network for complex tasks.
#
# Their main drawbacks are computational and data requirements.

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # Summary: Part 5
#
# * **CNNs:** Compositions of convolutional + pooling layers followed by dense layers
# * **Famous architectures:** LeNet (digit recognition), AlexNet (ImageNet classification), and many others
# * **Hierarchical features:** Early layers detect edges, middle layers detect object parts, late layers detect objects
# * **Visualization:** Examining activation maps reveals what features each layer has learned
# * **Transfer learning:** Pre-trained CNNs serve as universal feature extractors for various vision tasks

# %% [markdown] editable=true slideshow={"slide_type": "slide"} tags=[]
# # **Hands-on**: PyTorch, CNNs
#
# Open `lecture10-Python-deep-learning-empty.ipynb` and follow the instructions.

# %% editable=true slideshow={"slide_type": "skip"} tags=[]
