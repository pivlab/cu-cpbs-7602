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
# # Lecture 10, hands-on: PyTorch, CNNs
# *(CPBS 7602: Introduction to Big Data in the Biomedical Sciences)*
#
# By __Milton Pividori__<br>Department of Biomedical Informatics<br>University of Colorado Anschutz Medical Campus

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# # Data setup
# - Make sure your environment has the following packages:
#   - PyTorch ([installation instructions](https://pytorch.org/get-started/locally/)); you shouldn't need `torchvision`:
#     ```bash
#     pip3 install torch --index-url https://download.pytorch.org/whl/cu126
#     ```

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Example 1: Logistic Regression with PyTorch
#
# Adapted from [pytorch-logistic-regression](https://github.com/carlosrcoelho/pytorch-logistic-regression/blob/main/pytorch_logistic_regression.ipynb)

# %% editable=true slideshow={"slide_type": ""} tags=[]
import torch
import torch.nn as nn
import numpy as np
from sklearn import datasets
from sklearn.preprocessing import StandardScaler  # for feature scaling
from sklearn.model_selection import train_test_split  # for train/test split

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Prepare the data

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Prepare data

bc = datasets.load_breast_cancer()
X, y = bc.data, bc.target

n_samples, n_features = X.shape
print(n_samples, n_features)

# %% editable=true slideshow={"slide_type": ""} tags=[]
# split data

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1234)

# %% editable=true slideshow={"slide_type": ""} tags=[]
# scale data

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# %% editable=true slideshow={"slide_type": ""} tags=[]
# convert to tensors

X_train = torch.from_numpy(X_train.astype(np.float32))
X_test = torch.from_numpy(X_test.astype(np.float32))
y_train = torch.from_numpy(y_train.astype(np.float32))
y_test = torch.from_numpy(y_test.astype(np.float32))

# %% editable=true slideshow={"slide_type": ""} tags=[]
# reshape y tensors

y_train = y_train.view(y_train.shape[0], 1)
y_test = y_test.view(y_test.shape[0], 1)

# %% editable=true slideshow={"slide_type": ""} tags=[]
y_train.shape

# %% editable=true slideshow={"slide_type": ""} tags=[]
y_test.shape


# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Prepare model

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Create model
# f = wx + b, sigmoid at the end

class LogisticRegression(nn.Module):

    def __init__(self, n_input_features):
        super(LogisticRegression, self).__init__()
        self.linear = nn.Linear(n_input_features, 1)

    def forward(self, x):
        y_predicted = torch.sigmoid(self.linear(x))
        return y_predicted
    
model = LogisticRegression(n_features)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Loss and Optimizer

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Loss and optimizer
# Note: We're using SGD (Stochastic Gradient Descent) optimizer here.
# This is a simple, classic optimizer. Example 2 will use Adam, a more sophisticated optimizer.

learning_rate = 0.01
criterion = nn.BCELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Training Loop
#
# **Note:** This example processes the entire dataset in each iteration (no mini-batches).
# This works for small datasets like this one, but larger datasets require batch processing (see Example 2).

# %% editable=true slideshow={"slide_type": ""} tags=[]
num_epochs = 100

for epoch in range(num_epochs):
    # zero gradients from previous iteration
    optimizer.zero_grad()

    # forward pass and loss
    y_predicted = model(X_train)
    loss = criterion(y_predicted, y_train)

    # backward pass (compute gradients)
    loss.backward()

    # update weights
    optimizer.step()

    if (epoch+1) % 10 == 0:
        print(f'epoch: {epoch+1}, loss = {loss.item():.4f}')

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Evaluate Model

# %% editable=true slideshow={"slide_type": ""} tags=[]
model.eval()  # Set model to evaluation mode
with torch.no_grad():
    y_predicted = model(X_test)  # no need to call model.forward()
    y_predicted_cls = y_predicted.round()   # round off to nearest class
    acc = y_predicted_cls.eq(y_test).sum() / float(y_test.shape[0])  # accuracy
    print(f'accuracy = {acc:.4f}')

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Question 1

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# How does this compare with the LogisticRegression implementation in scikit-learn?

# %% editable=true slideshow={"slide_type": ""} tags=[]
## add code

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Example 2: Multi-layer Perceptron (MLP) with PyTorch
#
# Adapted from [medium](https://medium.com/@mn05052002/building-a-simple-mlp-from-scratch-using-pytorch-7d50ca66512b).
#
# **Key differences from Example 1:**
# - Uses **mini-batch processing** with DataLoader (essential for larger datasets and deeper networks)
# - Uses **Adam optimizer** instead of SGD (Adam adapts learning rates automatically)
# - Implements proper **train/eval modes** (important when using dropout or batch normalization)
# - More complex architecture with **multiple hidden layers**

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Import modules

# %% editable=true slideshow={"slide_type": ""} tags=[]
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import make_moons, load_iris
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Prepare the data
#
# Pick below a dataset you would like to test

# %% editable=true slideshow={"slide_type": ""} tags=[]
# # Generate synthetic  dataset
# X, y = make_moons(n_samples=1000, noise=0.3, random_state=42)

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Use real dataset
X, y = load_iris(return_X_y=True)

# %% editable=true slideshow={"slide_type": ""} tags=[]
# data splitting

num_features = X.shape[1]
num_labels = np.unique(y).shape[0]

X_train, X_test, y_train_idx, y_test_idx = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardize the data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Convert to PyTorch tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train_idx, dtype=torch.long)
y_test_tensor = torch.tensor(y_test_idx, dtype=torch.long)

# %% editable=true slideshow={"slide_type": ""} tags=[]
sns.scatterplot(x=X[:, 0], y=X[:, 1], hue=y)

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Create DataLoader for batch processing
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

batch_size = 16

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# %% editable=true slideshow={"slide_type": ""} tags=[]
X_train.shape

# %% editable=true slideshow={"slide_type": ""} tags=[]
y_train_tensor.shape


# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Prepare model

# %% editable=true slideshow={"slide_type": ""} tags=[]
class MLP(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size, dropout_rate=None):
        super(MLP, self).__init__()
        
        # Create list to hold all layers
        layers = []
        
        # Input layer
        layers.append(nn.Linear(input_size, hidden_sizes[0]))
        layers.append(nn.ReLU())
        if dropout_rate is not None:
            layers.append(nn.Dropout(dropout_rate))
        
        # Hidden layers
        for i in range(len(hidden_sizes)-1):
            layers.append(nn.Linear(hidden_sizes[i], hidden_sizes[i+1]))
            layers.append(nn.ReLU())
            if dropout_rate is not None:
                layers.append(nn.Dropout(dropout_rate))
        
        # Output layer
        layers.append(nn.Linear(hidden_sizes[-1], output_size))
        # layers.append(nn.Sigmoid())  # For binary classification
        
        # Combine all layers into a sequential model
        self.model = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.model(x)


# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Loss and Optimizer

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Define model hyperparameters
input_size = num_features  # Our data has 4 (Iris) features
hidden_sizes = [64, 32]  # Two hidden layers with 64 and 32 neurons
output_size = num_labels  # Number of classes (3 for Iris)

# Create the model
model = MLP(input_size, hidden_sizes, output_size)#, dropout_rate=0.2)
print(model)

# Define loss function and optimizer
# CrossEntropyLoss is the standard choice for multi-class classification
# It combines LogSoftmax and NLLLoss, so we don't need softmax in the model
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Training Loop

# %% editable=true slideshow={"slide_type": ""} tags=[]
def train_model(model, train_loader, criterion, optimizer, num_epochs=100):
    # Lists to store metrics
    train_losses = []
    val_losses = []
    
    for epoch in range(num_epochs):
        # training loop
        model.train()  # Set model to training mode
        running_loss = 0.0
        
        for inputs, targets in train_loader:
            # Zero the parameter gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
        
        # Calculate epoch loss
        epoch_loss = running_loss / len(train_loader.dataset)
        train_losses.append(epoch_loss)

        # validation loop
        model.eval()
        test_loss = 0.0
        
        # No gradient calculation needed for evaluation
        with torch.no_grad():
            for inputs, targets in test_loader:
                # Forward pass
                outputs = model(inputs)
                
                # Calculate loss
                loss = criterion(outputs, targets)
                test_loss += loss.item() * inputs.size(0)
            
            val_epoch_loss = test_loss / len(test_loader.dataset)
            val_losses.append(val_epoch_loss)
        
        # Print progress
        if (epoch+1) % 5 == 0:
            print(f'Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}')
    
    return train_losses, val_losses

# Train the model
train_losses, val_losses = train_model(model, train_loader, criterion, optimizer, num_epochs=20)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Evaluate Model

# %% editable=true slideshow={"slide_type": ""} tags=[]
plt.figure(figsize=(10, 5))
plt.plot(train_losses, label='Training Loss')
plt.plot(val_losses, label='Validation Loss')
plt.title('Training Loss Over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Evaluate model accuracy on test set
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for xb, yb in test_loader:
        logits = model(xb)
        preds_class = logits.argmax(dim=1)

        correct += (preds_class == yb).sum().item()
        total += xb.size(0)

test_acc = correct / total
print(f"\nTest accuracy: {test_acc * 100:.4f}%")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Question 2

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Looking at the training and validation losses (curves above), what would be a strategy to improve accuracy on the test set?

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Question 3

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Compare your logistic regression model implemented in PyTorch with the MLP in the breast cancer dataset (from Example 1).

# %% editable=true slideshow={"slide_type": ""} tags=[]
## add code

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Question 4

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Compare your logistic regression model implemented in PyTorch with the MLP using the Moons dataset (from Example 2).

# %% editable=true slideshow={"slide_type": ""} tags=[]
## add code

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ## Example 3: Predicting handwritten digits with CNNs

# %% editable=true slideshow={"slide_type": ""} tags=[]
from sklearn.datasets import load_digits

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Prepare the data

# %% editable=true slideshow={"slide_type": ""} tags=[]
digits = load_digits()
X = digits.images
y = digits.target

# %% editable=true slideshow={"slide_type": ""} tags=[]
X.shape

# %% editable=true slideshow={"slide_type": ""} tags=[]
y.shape

# %% editable=true slideshow={"slide_type": ""} tags=[]
X.max()

# %% editable=true slideshow={"slide_type": ""} tags=[]
# normalize to [0, 1] and add channel dimension (C=1)
# original data is in [0, 16]
X = X / 16.0
# shape: (n_samples, 1, 8, 8)
X = X[:, None, :, :]

# %% editable=true slideshow={"slide_type": ""} tags=[]
X.shape

# %% editable=true slideshow={"slide_type": ""} tags=[]
X[0]

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Train/val split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Convert to PyTorch tensors
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)

X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.long)

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Create DataLoaders
batch_size = 64

train_ds = TensorDataset(X_train_t, y_train_t)
test_ds = TensorDataset(X_test_t, y_test_t)

train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)


# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Prepare model

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Define a simple CNN for 8x8 images
class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_layers = nn.Sequential(
            # input: (1, 8, 8)
            nn.Conv2d(1, 16, kernel_size=3, padding=1),  # -> (16, 8, 8)
            nn.ReLU(),
            nn.MaxPool2d(2),                            # -> (16, 4, 4)

            nn.Conv2d(16, 32, kernel_size=3, padding=1), # -> (32, 4, 4)
            nn.ReLU(),
            nn.MaxPool2d(2),                             # -> (32, 2, 2)
        )

        # after convs: 32 channels, 2x2 => 32 * 2 * 2 = 128 features
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 2 * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 10)  # 10 classes: digits 0-9
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x


# %% editable=true slideshow={"slide_type": ""} tags=[]
# training setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
model = DigitCNN().to(device)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Loss and Optimizer

# %% editable=true slideshow={"slide_type": ""} tags=[]
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Training Loop

# %% editable=true slideshow={"slide_type": ""} tags=[]
num_epochs = 15

for epoch in range(num_epochs):
    # Train
    model.train()
    running_loss = 0.0

    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * xb.size(0)

    epoch_loss = running_loss / len(train_loader.dataset)

    # Evaluate
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            preds = logits.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)

    accuracy = correct / total
    print(f"Epoch {epoch+1:02d}/{num_epochs}  "
          f"Loss: {epoch_loss:.4f}  "
          f"Test Acc: {accuracy:.4f}")

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Example predictions on single samples

# %% editable=true slideshow={"slide_type": ""} tags=[]
# Example: predict on one sample
model.eval()
i = 0
with torch.no_grad():
    sample = X_test_t[i:(i+1)].to(device)     # shape (1, 1, 8, 8)
    logits = model(sample)
    pred = logits.argmax(dim=1).item()

print("True label:", y_test[i])
print("Predicted :", pred)

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Question 5

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# How does this compare with the MLP we trained in lecture 1?

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# ### Challenge

# %% [markdown] editable=true slideshow={"slide_type": ""} tags=[]
# Play with the parameters (number of layers, layer sizes, etc) and hyperparameters (batch size, learning rate of the optimizer, etc) of your CNN model to obtain maximum accuracy on the test set.

# %% editable=true slideshow={"slide_type": ""} tags=[]
