import torch
import torch.nn as nn
from torch.nn import functional as F, init
import torch.optim as optim
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from torch import Tensor
from torch.nn.parameter import Parameter, UninitializedParameter
import math
from My_DropConnect_Modules import *

class LinearModel_2Layer(nn.Module):
    def __init__(self, size1, size2):
        super().__init__()
        self.fc1 = nn.Linear(28*28, size1)
        self.fc2 = nn.Linear(size1, size2)
        self.fc3 = nn.Linear(size2, 10)

    def forward(self, x):
        x = x.view(-1, 28*28)  # Flatten the image
        x = F.relu(self.fc1(x))  # ReLU activation
        x = F.relu(self.fc2(x))  # ReLU activation
        x = self.fc3(x) # Output layer
        return x
    
class DropOut_2Layer(nn.Module):
    def __init__(self, size1, size2, p):
        super().__init__()
        self.dropout0 = nn.Dropout(p)
        self.fc1 = nn.Linear(28*28, size1)
        self.dropout1 = nn.Dropout(p)
        self.fc2 = nn.Linear(size1, size2)
        self.dropout2 = nn.Dropout(p)
        self.fc3 = nn.Linear(size2, 10)

    def forward(self, x):
        x = x.view(-1, 28*28)  # Flatten the image
        x = self.dropout0(x)
        x = F.relu(self.fc1(x))  # ReLU activation
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))  # ReLU activation
        x = self.dropout2(x)
        x = self.fc3(x)  # Output layer
        return x

class DropConnect_2Layer(nn.Module):
    def __init__(self, size1, size2, p):
        super().__init__()
        self.fc1 = DropConnect(28*28, size1, p)
        self.fc2 = DropConnect(size1, size2, p)
        self.fc3 = DropConnect(size2, 10, p)

    def forward(self, x):
        x = x.view(-1, 28*28)  # Flatten the image
        x = F.relu(self.fc1(x)) # ReLU activation
        x = F.relu(self.fc2(x)) # ReLU activation
        x = self.fc3(x)  # Output layer
        return x

class LinearModel_3Layer(nn.Module):
    def __init__(self, size1, size2, size3):
        super().__init__()
        self.fc1 = nn.Linear(28*28, size1)
        self.fc2 = nn.Linear(size1, size2)
        self.fc3 = nn.Linear(size2, size3)
        self.fc4 = nn.Linear(size3, 10)

    def forward(self, x):
        x = x.view(-1, 28*28)  # Flatten the image
        x = F.relu(self.fc1(x))  # ReLU activation
        x = F.relu(self.fc2(x))  # ReLU activation
        x = F.relu(self.fc3(x))  # ReLU activation
        x = self.fc4(x)  # Output layer
        return x
    
class DropOut_3Layer(nn.Module):
    def __init__(self, size1, size2, size3, p):
        super().__init__()
        self.dropout0 = nn.Dropout(p)
        self.fc1 = nn.Linear(28*28, size1)
        self.dropout1 = nn.Dropout(p)
        self.fc2 = nn.Linear(size1, size2)
        self.dropout2 = nn.Dropout(p)
        self.fc3 = nn.Linear(size2, size3)
        self.dropout3 = nn.Dropout(p)
        self.fc4 = nn.Linear(size3, 10)

    def forward(self, x):
        x = x.view(-1, 28*28)  # Flatten the image
        x = self.dropout0(x)
        x = F.relu(self.fc1(x))  # ReLU activation
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))  # ReLU activation
        x = self.dropout2(x)
        x = F.relu(self.fc3(x))  # ReLU activation
        x = self.dropout3(x)
        x = self.fc4(x)  # Output layer
        return x

class DropConnect_3Layer(nn.Module):
    def __init__(self, size1, size2, size3, p):
        super().__init__()
        self.fc1 = DropConnect(28*28, size1, p)
        self.fc2 = DropConnect(size1, size2, p)
        self.fc3 = DropConnect(size2, size3, p)
        self.fc4 = DropConnect(size3, 10, p)

    def forward(self, x):
        x = x.view(-1, 28*28)  # Flatten the image
        x = F.relu(self.fc1(x)) # ReLU activation
        x = F.relu(self.fc2(x)) # ReLU activation
        x = F.relu(self.fc3(x)) # ReLU activation
        x = self.fc4(x)  # Output layer
        return x

class Hybrid1_Net(nn.Module):
    def __init__(self, size1, size2, p):
        super().__init__()
        self.dropout0 = nn.Dropout(p)
        self.fc1 = nn.Linear(28*28, size1)
        self.fc2 = DropConnect(size1, size2, p)
        self.fc3 = DropConnect(size2, 10, p)

    def forward(self, x):
        x = x.view(-1, 28*28)  # Flatten the image
        x = self.dropout0(x)
        x = F.relu(self.fc1(x)) # ReLU activation
        x = F.relu(self.fc2(x)) # ReLU activation
        x = self.fc3(x)  # Output layer
        return x

class Hybrid2_Net(nn.Module):
    def __init__(self, size1, size2, p):
        super().__init__()
        self.fc1 = DropConnect(28*28, size1, p)
        self.fc2 = DropConnect(size1, size2, p)
        self.dropout2 = nn.Dropout(p)
        self.fc3 = nn.Linear(size2, 10)

    def forward(self, x):
        x = x.view(-1, 28*28)  # Flatten the image
        x = F.relu(self.fc1(x)) # ReLU activation
        x = F.relu(self.fc2(x)) # ReLU activation
        x = self.dropout2(x)
        x = self.fc3(x)  # Output layer
        return x