# Borrowed from GotenNet: https://github.com/sarpaykent/GotenNet
#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import csv
import json
import math
import numpy as np
import time
import pandas as pd
import random
import inspect
import bisect
import pickle
import shutil
import lmdb
import h5py
from types import SimpleNamespace
from typing import Callable, List, Mapping, Optional, Tuple, Union
from functools import partial

from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
import torch.optim as optim
from torch.utils.data import Dataset
from torch import Tensor
from torch.nn.init import constant_, xavier_uniform_

zeros_initializer = partial(constant_, val=0.0)

from torch_geometric.nn import MessagePassing
from torch_geometric.typing import OptTensor
from torch_geometric.utils import scatter, softmax
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader

from torch_cluster import radius_graph

import lightning.pytorch as pl

import e3nn
import e3nn.o3 as o3

pl.seed_everything(42)
torch.set_float32_matmul_precision('high')


# In[2]:


def get_split_sizes_from_lmax(lmax: int, start: int = 1) -> List[int]:
    """
    Return split sizes for torch.split based on lmax.

    This function calculates the dimensions of spherical harmonic components
    for each angular momentum value from start to lmax.

    Args:
        lmax: Maximum angular momentum value
        start: Starting angular momentum value (default: 1)

    Returns:
        List of split sizes for torch.split (sizes of spherical harmonic components)
    """
    return [2 * l + 1 for l in range(start, lmax + 1)]


# In[3]:


def split_to_components(
    tensor: Tensor, lmax: int, start: int = 1, dim: int = -1
) -> List[Tensor]:
    """
    Split a tensor into its spherical harmonic components.

    This function splits a tensor containing concatenated spherical harmonic components
    into a list of separate tensors, each corresponding to a specific angular momentum.

    Args:
        tensor: The tensor to split [*, sum(2l+1 for l in range(start, lmax+1)), *]
        lmax: Maximum angular momentum value
        start: Starting angular momentum value (default: 1)
        dim: The dimension to split along (default: -1)

    Returns:
        List of tensors, each representing a spherical harmonic component
    """
    split_sizes = get_split_sizes_from_lmax(lmax, start=start)
    components = torch.split(tensor, split_sizes, dim=dim)
    return components


# In[4]:


class CosineCutoff(nn.Module):
    """
    Cosine cutoff function.

    Smoothly reduces values to zero based on a cutoff radius using a cosine function.

    Args:
        cutoff (float): Cutoff radius.
    """
    def __init__(self, cutoff):
        super(CosineCutoff, self).__init__()

        if isinstance(cutoff, torch.Tensor):
            cutoff = cutoff.item()
        self.cutoff = cutoff

    def forward(self, distances):
        cutoffs = 0.5 * (torch.cos(distances * math.pi / self.cutoff) + 1.0)
        cutoffs = cutoffs * (distances < self.cutoff).float()
        return cutoffs


# In[5]:


class Dense(nn.Linear):
    """
    Fully connected linear layer with optional activation and normalization.
    Applies a linear transformation followed by optional normalization and activation.
    Borrowed from https://github.com/atomistic-machine-learning/schnetpack/blob/master/src/schnetpack/nn/base.py

    Args:
        in_features (int): Number of input features.
        out_features (int): Number of output features.
        bias (bool, optional): If False, the layer will not adapt bias. Defaults to True.
        activation (callable, optional): Activation function. If None, no activation is used. Defaults to None.
        weight_init (callable, optional): Weight initializer. Defaults to xavier_uniform_.
        bias_init (callable, optional): Bias initializer. Defaults to zeros_initializer.
        norm (str, optional): Normalization type ('layer', 'batch', 'instance', or None). Defaults to None.
        gain (float, optional): Gain for weight initialization if applicable. Defaults to None.
    """
    def __init__(
        self,
        in_features,
        out_features,
        bias=True,
        activation=None,
        weight_init=xavier_uniform_,
        bias_init=zeros_initializer,
        norm=None,
        gain=None,
        dropout=0.0,
    ):
        # initialize linear layer y = xW^T + b
        self.weight_init = weight_init
        self.bias_init = bias_init
        self.gain = gain
        super(Dense, self).__init__(in_features, out_features, bias)
        # Initialize activation function
        if inspect.isclass(activation):
            self.activation = activation()
        self.activation = activation

        if norm == 'layer':
            self.norm = nn.LayerNorm(out_features)
        elif norm == 'batch':
            self.norm = nn.BatchNorm1d(out_features)
        elif norm == 'instance':
            self.norm = nn.InstanceNorm1d(out_features)
        else:
            self.norm = None
        self.dropout=nn.Dropout(p=dropout)

    def reset_parameters(self):
        """Reinitialize model weight and bias values."""
        if self.gain:
            self.weight_init(self.weight, gain=self.gain)
        else:
            self.weight_init(self.weight)
        if self.bias is not None:
            self.bias_init(self.bias)

    def forward(self, inputs):
        """Compute layer output.

        Args:
            inputs (dict of torch.Tensor): batch of input values.

        Returns:
            torch.Tensor: layer output.

        """
        # compute linear layer y = xW^T + b
        y = super(Dense, self).forward(inputs)
        if self.norm is not None:
            y = self.norm(y)
        # add activation function
        if self.activation:
            y = self.activation(y)
        y=self.dropout(y)
        return y


# In[6]:


class MLP(nn.Module):
    """
    Multi-layer perceptron with configurable hidden dimensions and activations.

    Args:
        hidden_dims (List[int]): List defining the dimensions of each layer,
            including input and output (e.g., [in_dim, hid1_dim, ..., out_dim]).
        bias (bool, optional): Whether to use bias in linear layers. Defaults to True.
        activation (callable, optional): Activation function for hidden layers. Defaults to None.
        last_activation (callable, optional): Activation function for the output layer. Defaults to None.
        weight_init (callable, optional): Weight initialization function. Defaults to xavier_uniform_.
        bias_init (callable, optional): Bias initialization function. Defaults to zeros_initializer.
        norm (str, optional): Normalization type ('layer', 'batch', 'instance', or ''). Defaults to ''.
    """
    def __init__(
        self,
        hidden_dims: List[int],
        bias=True,
        activation=None,
        last_activation=None,
        weight_init=xavier_uniform_,
        bias_init=zeros_initializer,
        norm='',
        dropout=0.0,
    ):
        super().__init__()

        # hidden_dims = [hidden, half, hidden]

        dims = hidden_dims
        n_layers = len(dims)

        DenseMLP = partial(Dense, bias=bias, weight_init=weight_init, bias_init=bias_init)

        self.dense_layers = nn.ModuleList([
                DenseMLP(dims[i], dims[i + 1], activation=activation, norm=norm, dropout=dropout)
                for i in range(n_layers - 2)
            ] + [DenseMLP(dims[-2], dims[-1], activation=last_activation)])

        self.layers = nn.Sequential(*self.dense_layers)

        self.reset_parameters()

    def reset_parameters(self):
        for m in self.dense_layers:
            m.reset_parameters()


    def forward(self, x):
        return self.layers(x)


# In[7]:


class ExpNormalSmearing(nn.Module):
    """
    Exponential Normal Smearing for radial basis functions.

    Uses exponentially spaced means and Gaussian functions for smearing distances.

    Args:
        cutoff (float, optional): Cutoff distance. Defaults to 5.0.
        n_rbf (int, optional): Number of radial basis functions. Defaults to 50.
        trainable (bool, optional): If True, means and betas are learnable parameters. Defaults to False.
    """
    def __init__(self, cutoff=5.0, n_rbf=50, trainable=False):
        super(ExpNormalSmearing, self).__init__()
        if isinstance(cutoff, torch.Tensor):
            cutoff = cutoff.item()
        self.cutoff = cutoff
        self.n_rbf = n_rbf
        self.trainable = trainable

        self.cutoff_fn = CosineCutoff(cutoff)
        self.alpha = 5.0 / cutoff

        means, betas = self._initial_params()
        if trainable:
            self.register_parameter("means", nn.Parameter(means))
            self.register_parameter("betas", nn.Parameter(betas))
        else:
            self.register_buffer("means", means)
            self.register_buffer("betas", betas)

    def _initial_params(self):
        start_value = torch.exp(torch.scalar_tensor(-self.cutoff))
        means = torch.linspace(start_value, 1, self.n_rbf)
        betas = torch.tensor([(2 / self.n_rbf * (1 - start_value)) ** -2] * self.n_rbf)
        return means, betas

    def reset_parameters(self):
        means, betas = self._initial_params()
        self.means.data.copy_(means)
        self.betas.data.copy_(betas)

    def forward(self, dist):
        dist = dist.unsqueeze(-1)
        return self.cutoff_fn(dist) * torch.exp(-self.betas * (torch.exp(self.alpha * (-dist)) - self.means) ** 2)


# In[8]:


class TensorInit(nn.Module):
    """
    Initializes high-degree tensor representations based on edge vectors using spherical harmonics.

    Computes real spherical harmonic components up to degree `l` from Cartesian edge vectors.

    Args:
        l (int, optional): Maximum degree (lmax) of spherical harmonics to compute. Defaults to 2.
    """
    def __init__(self, l=2):
        super(TensorInit, self).__init__()
        self.l = l

    def forward(self, edge_vec):
        edge_sh = self._calculate_components(self.l, edge_vec[..., 0], edge_vec[..., 1], edge_vec[..., 2])
        return edge_sh

    @property
    def tensor_size(self):
        return ((self.l + 1) ** 2) - 1

    @staticmethod
    def _calculate_components(lmax: int, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """
        Calculate Cartesian spherical harmonic components up to lmax.

        Based on explicit formulas (potentially derived or adapted from sources like e3nn).
        This implementation calculates components excluding the l=0 (scalar) part.

        Args:
            lmax (int): Maximum degree to compute.
            x (Tensor): x-components of vectors. Shape: [num_edges]
            y (Tensor): y-components of vectors. Shape: [num_edges]
            z (Tensor): z-components of vectors. Shape: [num_edges]

        Returns:
            Tensor: Stacked spherical harmonic components. Shape: [num_edges, (lmax+1)**2 - 1]
        """
        # l=1 components (proportional to x, y, z)
        sh_1_0 = math.sqrt(3) * x
        sh_1_1 = math.sqrt(3) * y
        sh_1_2 = math.sqrt(3) * z

        if lmax == 1:
            return torch.stack([sh_1_0, sh_1_1, sh_1_2], dim=-1)

        # (x^2, y^2, z^2) ^2

        sh_2_0 = math.sqrt(15) * x * z
        sh_2_1 = math.sqrt(15) * x * y
        y2 = y.pow(2)
        x2z2 = x.pow(2) + z.pow(2)
        sh_2_2 = math.sqrt(5) * (y2 - (1 / 2) * x2z2)
        sh_2_3 = math.sqrt(15) * y * z
        sh_2_4 = (1 / 2) * math.sqrt(15) * (z.pow(2) - x.pow(2))
    
        if lmax == 2:
            return torch.stack([sh_1_0, sh_1_1, sh_1_2, sh_2_0, sh_2_1, sh_2_2, sh_2_3, sh_2_4], dim=-1)
            
        # Borrowed from e3nn: https://github.com/e3nn/e3nn/blob/main/e3nn/o3/_spherical_harmonics.py#L188
        sh_3_0 = (1 / 6) * math.sqrt(42) * (sh_2_0 * z + sh_2_4 * x)
        sh_3_1 = math.sqrt(7) * sh_2_0 * y
        sh_3_2 = (1 / 8) * math.sqrt(168) * (4.0 * y2 - x2z2) * x
        sh_3_3 = (1 / 2) * math.sqrt(7) * y * (2.0 * y2 - 3.0 * x2z2)
        sh_3_4 = (1 / 8) * math.sqrt(168) * z * (4.0 * y2 - x2z2)
        sh_3_5 = math.sqrt(7) * sh_2_4 * y
        sh_3_6 = (1 / 6) * math.sqrt(42) * (sh_2_4 * z - sh_2_0 * x)

        if lmax == 3:
            return torch.stack(
                [
                    sh_1_0,
                    sh_1_1,
                    sh_1_2,
                    sh_2_0,
                    sh_2_1,
                    sh_2_2,
                    sh_2_3,
                    sh_2_4,
                    sh_3_0,
                    sh_3_1,
                    sh_3_2,
                    sh_3_3,
                    sh_3_4,
                    sh_3_5,
                    sh_3_6,
                ],
                dim=-1,
            )

        sh_4_0 = (3 / 4) * math.sqrt(2) * (sh_3_0 * z + sh_3_6 * x)
        sh_4_1 = (3 / 4) * sh_3_0 * y + (3 / 8) * math.sqrt(6) * sh_3_1 * z + (3 / 8) * math.sqrt(6) * sh_3_5 * x
        sh_4_2 = (
                -3 / 56 * math.sqrt(14) * sh_3_0 * z
                + (3 / 14) * math.sqrt(21) * sh_3_1 * y
                + (3 / 56) * math.sqrt(210) * sh_3_2 * z
                + (3 / 56) * math.sqrt(210) * sh_3_4 * x
                + (3 / 56) * math.sqrt(14) * sh_3_6 * x
        )
        sh_4_3 = (
                -3 / 56 * math.sqrt(42) * sh_3_1 * z
                + (3 / 28) * math.sqrt(105) * sh_3_2 * y
                + (3 / 28) * math.sqrt(70) * sh_3_3 * x
                + (3 / 56) * math.sqrt(42) * sh_3_5 * x
        )
        sh_4_4 = -3 / 28 * math.sqrt(42) * sh_3_2 * x + (3 / 7) * math.sqrt(7) * sh_3_3 * y - 3 / 28 * math.sqrt(
            42) * sh_3_4 * z
        sh_4_5 = (
                -3 / 56 * math.sqrt(42) * sh_3_1 * x
                + (3 / 28) * math.sqrt(70) * sh_3_3 * z
                + (3 / 28) * math.sqrt(105) * sh_3_4 * y
                - 3 / 56 * math.sqrt(42) * sh_3_5 * z
        )
        sh_4_6 = (
                -3 / 56 * math.sqrt(14) * sh_3_0 * x
                - 3 / 56 * math.sqrt(210) * sh_3_2 * x
                + (3 / 56) * math.sqrt(210) * sh_3_4 * z
                + (3 / 14) * math.sqrt(21) * sh_3_5 * y
                - 3 / 56 * math.sqrt(14) * sh_3_6 * z
        )
        sh_4_7 = -3 / 8 * math.sqrt(6) * sh_3_1 * x + (3 / 8) * math.sqrt(6) * sh_3_5 * z + (3 / 4) * sh_3_6 * y
        sh_4_8 = (3 / 4) * math.sqrt(2) * (-sh_3_0 * x + sh_3_6 * z)
        if lmax == 4:
            return torch.stack(
                [
                    sh_1_0,
                    sh_1_1,
                    sh_1_2,
                    sh_2_0,
                    sh_2_1,
                    sh_2_2,
                    sh_2_3,
                    sh_2_4,
                    sh_3_0,
                    sh_3_1,
                    sh_3_2,
                    sh_3_3,
                    sh_3_4,
                    sh_3_5,
                    sh_3_6,
                    sh_4_0,
                    sh_4_1,
                    sh_4_2,
                    sh_4_3,
                    sh_4_4,
                    sh_4_5,
                    sh_4_6,
                    sh_4_7,
                    sh_4_8,
                ],
                dim=-1,
            )

        sh_5_0 = (1 / 10) * math.sqrt(110) * (sh_4_0 * z + sh_4_8 * x)
        sh_5_1 = (1 / 5) * math.sqrt(11) * sh_4_0 * y + (1 / 5) * math.sqrt(22) * sh_4_1 * z + (1 / 5) * math.sqrt(
            22) * sh_4_7 * x
        sh_5_2 = (
                -1 / 30 * math.sqrt(22) * sh_4_0 * z
                + (4 / 15) * math.sqrt(11) * sh_4_1 * y
                + (1 / 15) * math.sqrt(154) * sh_4_2 * z
                + (1 / 15) * math.sqrt(154) * sh_4_6 * x
                + (1 / 30) * math.sqrt(22) * sh_4_8 * x
        )
        sh_5_3 = (
                -1 / 30 * math.sqrt(66) * sh_4_1 * z
                + (1 / 15) * math.sqrt(231) * sh_4_2 * y
                + (1 / 30) * math.sqrt(462) * sh_4_3 * z
                + (1 / 30) * math.sqrt(462) * sh_4_5 * x
                + (1 / 30) * math.sqrt(66) * sh_4_7 * x
        )
        sh_5_4 = (
                -1 / 15 * math.sqrt(33) * sh_4_2 * z
                + (2 / 15) * math.sqrt(66) * sh_4_3 * y
                + (1 / 15) * math.sqrt(165) * sh_4_4 * x
                + (1 / 15) * math.sqrt(33) * sh_4_6 * x
        )
        sh_5_5 = (
                -1 / 15 * math.sqrt(110) * sh_4_3 * x + (1 / 3) * math.sqrt(11) * sh_4_4 * y - 1 / 15 * math.sqrt(
            110) * sh_4_5 * z
        )
        sh_5_6 = (
                -1 / 15 * math.sqrt(33) * sh_4_2 * x
                + (1 / 15) * math.sqrt(165) * sh_4_4 * z
                + (2 / 15) * math.sqrt(66) * sh_4_5 * y
                - 1 / 15 * math.sqrt(33) * sh_4_6 * z
        )
        sh_5_7 = (
                -1 / 30 * math.sqrt(66) * sh_4_1 * x
                - 1 / 30 * math.sqrt(462) * sh_4_3 * x
                + (1 / 30) * math.sqrt(462) * sh_4_5 * z
                + (1 / 15) * math.sqrt(231) * sh_4_6 * y
                - 1 / 30 * math.sqrt(66) * sh_4_7 * z
        )
        sh_5_8 = (
                -1 / 30 * math.sqrt(22) * sh_4_0 * x
                - 1 / 15 * math.sqrt(154) * sh_4_2 * x
                + (1 / 15) * math.sqrt(154) * sh_4_6 * z
                + (4 / 15) * math.sqrt(11) * sh_4_7 * y
                - 1 / 30 * math.sqrt(22) * sh_4_8 * z
        )
        sh_5_9 = -1 / 5 * math.sqrt(22) * sh_4_1 * x + (1 / 5) * math.sqrt(22) * sh_4_7 * z + (1 / 5) * math.sqrt(
            11) * sh_4_8 * y
        sh_5_10 = (1 / 10) * math.sqrt(110) * (-sh_4_0 * x + sh_4_8 * z)
        if lmax == 5:
            return torch.stack(
                [
                    sh_1_0,
                    sh_1_1,
                    sh_1_2,
                    sh_2_0,
                    sh_2_1,
                    sh_2_2,
                    sh_2_3,
                    sh_2_4,
                    sh_3_0,
                    sh_3_1,
                    sh_3_2,
                    sh_3_3,
                    sh_3_4,
                    sh_3_5,
                    sh_3_6,
                    sh_4_0,
                    sh_4_1,
                    sh_4_2,
                    sh_4_3,
                    sh_4_4,
                    sh_4_5,
                    sh_4_6,
                    sh_4_7,
                    sh_4_8,
                    sh_5_0,
                    sh_5_1,
                    sh_5_2,
                    sh_5_3,
                    sh_5_4,
                    sh_5_5,
                    sh_5_6,
                    sh_5_7,
                    sh_5_8,
                    sh_5_9,
                    sh_5_10,
                ],
                dim=-1,
            )

        sh_6_0 = (1 / 6) * math.sqrt(39) * (sh_5_0 * z + sh_5_10 * x)
        sh_6_1 = (
                (1 / 6) * math.sqrt(13) * sh_5_0 * y + (1 / 12) * math.sqrt(130) * sh_5_1 * z + (1 / 12) * math.sqrt(
            130) * sh_5_9 * x
        )
        sh_6_2 = (
                -1 / 132 * math.sqrt(286) * sh_5_0 * z
                + (1 / 33) * math.sqrt(715) * sh_5_1 * y
                + (1 / 132) * math.sqrt(286) * sh_5_10 * x
                + (1 / 44) * math.sqrt(1430) * sh_5_2 * z
                + (1 / 44) * math.sqrt(1430) * sh_5_8 * x
        )
        sh_6_3 = (
                -1 / 132 * math.sqrt(858) * sh_5_1 * z
                + (1 / 22) * math.sqrt(429) * sh_5_2 * y
                + (1 / 22) * math.sqrt(286) * sh_5_3 * z
                + (1 / 22) * math.sqrt(286) * sh_5_7 * x
                + (1 / 132) * math.sqrt(858) * sh_5_9 * x
        )
        sh_6_4 = (
                -1 / 66 * math.sqrt(429) * sh_5_2 * z
                + (2 / 33) * math.sqrt(286) * sh_5_3 * y
                + (1 / 66) * math.sqrt(2002) * sh_5_4 * z
                + (1 / 66) * math.sqrt(2002) * sh_5_6 * x
                + (1 / 66) * math.sqrt(429) * sh_5_8 * x
        )
        sh_6_5 = (
                -1 / 66 * math.sqrt(715) * sh_5_3 * z
                + (1 / 66) * math.sqrt(5005) * sh_5_4 * y
                + (1 / 66) * math.sqrt(3003) * sh_5_5 * x
                + (1 / 66) * math.sqrt(715) * sh_5_7 * x
        )
        sh_6_6 = (
                -1 / 66 * math.sqrt(2145) * sh_5_4 * x + (1 / 11) * math.sqrt(143) * sh_5_5 * y - 1 / 66 * math.sqrt(
            2145) * sh_5_6 * z
        )
        sh_6_7 = (
                -1 / 66 * math.sqrt(715) * sh_5_3 * x
                + (1 / 66) * math.sqrt(3003) * sh_5_5 * z
                + (1 / 66) * math.sqrt(5005) * sh_5_6 * y
                - 1 / 66 * math.sqrt(715) * sh_5_7 * z
        )
        sh_6_8 = (
                -1 / 66 * math.sqrt(429) * sh_5_2 * x
                - 1 / 66 * math.sqrt(2002) * sh_5_4 * x
                + (1 / 66) * math.sqrt(2002) * sh_5_6 * z
                + (2 / 33) * math.sqrt(286) * sh_5_7 * y
                - 1 / 66 * math.sqrt(429) * sh_5_8 * z
        )
        sh_6_9 = (
                -1 / 132 * math.sqrt(858) * sh_5_1 * x
                - 1 / 22 * math.sqrt(286) * sh_5_3 * x
                + (1 / 22) * math.sqrt(286) * sh_5_7 * z
                + (1 / 22) * math.sqrt(429) * sh_5_8 * y
                - 1 / 132 * math.sqrt(858) * sh_5_9 * z
        )
        sh_6_10 = (
                -1 / 132 * math.sqrt(286) * sh_5_0 * x
                - 1 / 132 * math.sqrt(286) * sh_5_10 * z
                - 1 / 44 * math.sqrt(1430) * sh_5_2 * x
                + (1 / 44) * math.sqrt(1430) * sh_5_8 * z
                + (1 / 33) * math.sqrt(715) * sh_5_9 * y
        )
        sh_6_11 = (
                -1 / 12 * math.sqrt(130) * sh_5_1 * x + (1 / 6) * math.sqrt(13) * sh_5_10 * y + (1 / 12) * math.sqrt(
            130) * sh_5_9 * z
        )
        sh_6_12 = (1 / 6) * math.sqrt(39) * (-sh_5_0 * x + sh_5_10 * z)
        if lmax == 6:
            return torch.stack(
                [
                    sh_1_0,
                    sh_1_1,
                    sh_1_2,
                    sh_2_0,
                    sh_2_1,
                    sh_2_2,
                    sh_2_3,
                    sh_2_4,
                    sh_3_0,
                    sh_3_1,
                    sh_3_2,
                    sh_3_3,
                    sh_3_4,
                    sh_3_5,
                    sh_3_6,
                    sh_4_0,
                    sh_4_1,
                    sh_4_2,
                    sh_4_3,
                    sh_4_4,
                    sh_4_5,
                    sh_4_6,
                    sh_4_7,
                    sh_4_8,
                    sh_5_0,
                    sh_5_1,
                    sh_5_2,
                    sh_5_3,
                    sh_5_4,
                    sh_5_5,
                    sh_5_6,
                    sh_5_7,
                    sh_5_8,
                    sh_5_9,
                    sh_5_10,
                    sh_6_0,
                    sh_6_1,
                    sh_6_2,
                    sh_6_3,
                    sh_6_4,
                    sh_6_5,
                    sh_6_6,
                    sh_6_7,
                    sh_6_8,
                    sh_6_9,
                    sh_6_10,
                    sh_6_11,
                    sh_6_12,
                ],
                dim=-1,
            )

        sh_7_0 = (1 / 14) * math.sqrt(210) * (sh_6_0 * z + sh_6_12 * x)
        sh_7_1 = (1 / 7) * math.sqrt(15) * sh_6_0 * y + (3 / 7) * math.sqrt(5) * sh_6_1 * z + (3 / 7) * math.sqrt(
            5) * sh_6_11 * x
        sh_7_2 = (
                -1 / 182 * math.sqrt(390) * sh_6_0 * z
                + (6 / 91) * math.sqrt(130) * sh_6_1 * y
                + (3 / 91) * math.sqrt(715) * sh_6_10 * x
                + (1 / 182) * math.sqrt(390) * sh_6_12 * x
                + (3 / 91) * math.sqrt(715) * sh_6_2 * z
        )
        sh_7_3 = (
                -3 / 182 * math.sqrt(130) * sh_6_1 * z
                + (3 / 182) * math.sqrt(130) * sh_6_11 * x
                + (3 / 91) * math.sqrt(715) * sh_6_2 * y
                + (5 / 182) * math.sqrt(858) * sh_6_3 * z
                + (5 / 182) * math.sqrt(858) * sh_6_9 * x
        )
        sh_7_4 = (
                (3 / 91) * math.sqrt(65) * sh_6_10 * x
                - 3 / 91 * math.sqrt(65) * sh_6_2 * z
                + (10 / 91) * math.sqrt(78) * sh_6_3 * y
                + (15 / 182) * math.sqrt(78) * sh_6_4 * z
                + (15 / 182) * math.sqrt(78) * sh_6_8 * x
        )
        sh_7_5 = (
                -5 / 91 * math.sqrt(39) * sh_6_3 * z
                + (15 / 91) * math.sqrt(39) * sh_6_4 * y
                + (3 / 91) * math.sqrt(390) * sh_6_5 * z
                + (3 / 91) * math.sqrt(390) * sh_6_7 * x
                + (5 / 91) * math.sqrt(39) * sh_6_9 * x
        )
        sh_7_6 = (
                -15 / 182 * math.sqrt(26) * sh_6_4 * z
                + (12 / 91) * math.sqrt(65) * sh_6_5 * y
                + (2 / 91) * math.sqrt(1365) * sh_6_6 * x
                + (15 / 182) * math.sqrt(26) * sh_6_8 * x
        )
        sh_7_7 = (
                -3 / 91 * math.sqrt(455) * sh_6_5 * x + (1 / 13) * math.sqrt(195) * sh_6_6 * y - 3 / 91 * math.sqrt(
            455) * sh_6_7 * z
        )
        sh_7_8 = (
                -15 / 182 * math.sqrt(26) * sh_6_4 * x
                + (2 / 91) * math.sqrt(1365) * sh_6_6 * z
                + (12 / 91) * math.sqrt(65) * sh_6_7 * y
                - 15 / 182 * math.sqrt(26) * sh_6_8 * z
        )
        sh_7_9 = (
                -5 / 91 * math.sqrt(39) * sh_6_3 * x
                - 3 / 91 * math.sqrt(390) * sh_6_5 * x
                + (3 / 91) * math.sqrt(390) * sh_6_7 * z
                + (15 / 91) * math.sqrt(39) * sh_6_8 * y
                - 5 / 91 * math.sqrt(39) * sh_6_9 * z
        )
        sh_7_10 = (
                -3 / 91 * math.sqrt(65) * sh_6_10 * z
                - 3 / 91 * math.sqrt(65) * sh_6_2 * x
                - 15 / 182 * math.sqrt(78) * sh_6_4 * x
                + (15 / 182) * math.sqrt(78) * sh_6_8 * z
                + (10 / 91) * math.sqrt(78) * sh_6_9 * y
        )
        sh_7_11 = (
                -3 / 182 * math.sqrt(130) * sh_6_1 * x
                + (3 / 91) * math.sqrt(715) * sh_6_10 * y
                - 3 / 182 * math.sqrt(130) * sh_6_11 * z
                - 5 / 182 * math.sqrt(858) * sh_6_3 * x
                + (5 / 182) * math.sqrt(858) * sh_6_9 * z
        )
        sh_7_12 = (
                -1 / 182 * math.sqrt(390) * sh_6_0 * x
                + (3 / 91) * math.sqrt(715) * sh_6_10 * z
                + (6 / 91) * math.sqrt(130) * sh_6_11 * y
                - 1 / 182 * math.sqrt(390) * sh_6_12 * z
                - 3 / 91 * math.sqrt(715) * sh_6_2 * x
        )
        sh_7_13 = -3 / 7 * math.sqrt(5) * sh_6_1 * x + (3 / 7) * math.sqrt(5) * sh_6_11 * z + (1 / 7) * math.sqrt(
            15) * sh_6_12 * y
        sh_7_14 = (1 / 14) * math.sqrt(210) * (-sh_6_0 * x + sh_6_12 * z)
        if lmax == 7:
            return torch.stack(
                [
                    sh_1_0,
                    sh_1_1,
                    sh_1_2,
                    sh_2_0,
                    sh_2_1,
                    sh_2_2,
                    sh_2_3,
                    sh_2_4,
                    sh_3_0,
                    sh_3_1,
                    sh_3_2,
                    sh_3_3,
                    sh_3_4,
                    sh_3_5,
                    sh_3_6,
                    sh_4_0,
                    sh_4_1,
                    sh_4_2,
                    sh_4_3,
                    sh_4_4,
                    sh_4_5,
                    sh_4_6,
                    sh_4_7,
                    sh_4_8,
                    sh_5_0,
                    sh_5_1,
                    sh_5_2,
                    sh_5_3,
                    sh_5_4,
                    sh_5_5,
                    sh_5_6,
                    sh_5_7,
                    sh_5_8,
                    sh_5_9,
                    sh_5_10,
                    sh_6_0,
                    sh_6_1,
                    sh_6_2,
                    sh_6_3,
                    sh_6_4,
                    sh_6_5,
                    sh_6_6,
                    sh_6_7,
                    sh_6_8,
                    sh_6_9,
                    sh_6_10,
                    sh_6_11,
                    sh_6_12,
                    sh_7_0,
                    sh_7_1,
                    sh_7_2,
                    sh_7_3,
                    sh_7_4,
                    sh_7_5,
                    sh_7_6,
                    sh_7_7,
                    sh_7_8,
                    sh_7_9,
                    sh_7_10,
                    sh_7_11,
                    sh_7_12,
                    sh_7_13,
                    sh_7_14,
                ],
                dim=-1,
            )

        sh_8_0 = (1 / 4) * math.sqrt(17) * (sh_7_0 * z + sh_7_14 * x)
        sh_8_1 = (
                (1 / 8) * math.sqrt(17) * sh_7_0 * y + (1 / 16) * math.sqrt(238) * sh_7_1 * z + (1 / 16) * math.sqrt(
            238) * sh_7_13 * x
        )
        sh_8_2 = (
                -1 / 240 * math.sqrt(510) * sh_7_0 * z
                + (1 / 60) * math.sqrt(1785) * sh_7_1 * y
                + (1 / 240) * math.sqrt(46410) * sh_7_12 * x
                + (1 / 240) * math.sqrt(510) * sh_7_14 * x
                + (1 / 240) * math.sqrt(46410) * sh_7_2 * z
        )
        sh_8_3 = (
                (1 / 80)
                * math.sqrt(2)
                * (
                        -math.sqrt(85) * sh_7_1 * z
                        + math.sqrt(2210) * sh_7_11 * x
                        + math.sqrt(85) * sh_7_13 * x
                        + math.sqrt(2210) * sh_7_2 * y
                        + math.sqrt(2210) * sh_7_3 * z
                )
        )
        sh_8_4 = (
                (1 / 40) * math.sqrt(935) * sh_7_10 * x
                + (1 / 40) * math.sqrt(85) * sh_7_12 * x
                - 1 / 40 * math.sqrt(85) * sh_7_2 * z
                + (1 / 10) * math.sqrt(85) * sh_7_3 * y
                + (1 / 40) * math.sqrt(935) * sh_7_4 * z
        )
        sh_8_5 = (
                (1 / 48)
                * math.sqrt(2)
                * (
                        math.sqrt(102) * sh_7_11 * x
                        - math.sqrt(102) * sh_7_3 * z
                        + math.sqrt(1122) * sh_7_4 * y
                        + math.sqrt(561) * sh_7_5 * z
                        + math.sqrt(561) * sh_7_9 * x
                )
        )
        sh_8_6 = (
                (1 / 16) * math.sqrt(34) * sh_7_10 * x
                - 1 / 16 * math.sqrt(34) * sh_7_4 * z
                + (1 / 4) * math.sqrt(17) * sh_7_5 * y
                + (1 / 16) * math.sqrt(102) * sh_7_6 * z
                + (1 / 16) * math.sqrt(102) * sh_7_8 * x
        )
        sh_8_7 = (
                -1 / 80 * math.sqrt(1190) * sh_7_5 * z
                + (1 / 40) * math.sqrt(1785) * sh_7_6 * y
                + (1 / 20) * math.sqrt(255) * sh_7_7 * x
                + (1 / 80) * math.sqrt(1190) * sh_7_9 * x
        )
        sh_8_8 = (
                -1 / 60 * math.sqrt(1785) * sh_7_6 * x + (1 / 15) * math.sqrt(255) * sh_7_7 * y - 1 / 60 * math.sqrt(
            1785) * sh_7_8 * z
        )
        sh_8_9 = (
                -1 / 80 * math.sqrt(1190) * sh_7_5 * x
                + (1 / 20) * math.sqrt(255) * sh_7_7 * z
                + (1 / 40) * math.sqrt(1785) * sh_7_8 * y
                - 1 / 80 * math.sqrt(1190) * sh_7_9 * z
        )
        sh_8_10 = (
                -1 / 16 * math.sqrt(34) * sh_7_10 * z
                - 1 / 16 * math.sqrt(34) * sh_7_4 * x
                - 1 / 16 * math.sqrt(102) * sh_7_6 * x
                + (1 / 16) * math.sqrt(102) * sh_7_8 * z
                + (1 / 4) * math.sqrt(17) * sh_7_9 * y
        )
        sh_8_11 = (
                (1 / 48)
                * math.sqrt(2)
                * (
                        math.sqrt(1122) * sh_7_10 * y
                        - math.sqrt(102) * sh_7_11 * z
                        - math.sqrt(102) * sh_7_3 * x
                        - math.sqrt(561) * sh_7_5 * x
                        + math.sqrt(561) * sh_7_9 * z
                )
        )
        sh_8_12 = (
                (1 / 40) * math.sqrt(935) * sh_7_10 * z
                + (1 / 10) * math.sqrt(85) * sh_7_11 * y
                - 1 / 40 * math.sqrt(85) * sh_7_12 * z
                - 1 / 40 * math.sqrt(85) * sh_7_2 * x
                - 1 / 40 * math.sqrt(935) * sh_7_4 * x
        )
        sh_8_13 = (
                (1 / 80)
                * math.sqrt(2)
                * (
                        -math.sqrt(85) * sh_7_1 * x
                        + math.sqrt(2210) * sh_7_11 * z
                        + math.sqrt(2210) * sh_7_12 * y
                        - math.sqrt(85) * sh_7_13 * z
                        - math.sqrt(2210) * sh_7_3 * x
                )
        )
        sh_8_14 = (
                -1 / 240 * math.sqrt(510) * sh_7_0 * x
                + (1 / 240) * math.sqrt(46410) * sh_7_12 * z
                + (1 / 60) * math.sqrt(1785) * sh_7_13 * y
                - 1 / 240 * math.sqrt(510) * sh_7_14 * z
                - 1 / 240 * math.sqrt(46410) * sh_7_2 * x
        )
        sh_8_15 = (
                -1 / 16 * math.sqrt(238) * sh_7_1 * x + (1 / 16) * math.sqrt(238) * sh_7_13 * z + (1 / 8) * math.sqrt(
            17) * sh_7_14 * y
        )
        sh_8_16 = (1 / 4) * math.sqrt(17) * (-sh_7_0 * x + sh_7_14 * z)
        if lmax == 8:
            return torch.stack(
                [
                    sh_1_0,
                    sh_1_1,
                    sh_1_2,
                    sh_2_0,
                    sh_2_1,
                    sh_2_2,
                    sh_2_3,
                    sh_2_4,
                    sh_3_0,
                    sh_3_1,
                    sh_3_2,
                    sh_3_3,
                    sh_3_4,
                    sh_3_5,
                    sh_3_6,
                    sh_4_0,
                    sh_4_1,
                    sh_4_2,
                    sh_4_3,
                    sh_4_4,
                    sh_4_5,
                    sh_4_6,
                    sh_4_7,
                    sh_4_8,
                    sh_5_0,
                    sh_5_1,
                    sh_5_2,
                    sh_5_3,
                    sh_5_4,
                    sh_5_5,
                    sh_5_6,
                    sh_5_7,
                    sh_5_8,
                    sh_5_9,
                    sh_5_10,
                    sh_6_0,
                    sh_6_1,
                    sh_6_2,
                    sh_6_3,
                    sh_6_4,
                    sh_6_5,
                    sh_6_6,
                    sh_6_7,
                    sh_6_8,
                    sh_6_9,
                    sh_6_10,
                    sh_6_11,
                    sh_6_12,
                    sh_7_0,
                    sh_7_1,
                    sh_7_2,
                    sh_7_3,
                    sh_7_4,
                    sh_7_5,
                    sh_7_6,
                    sh_7_7,
                    sh_7_8,
                    sh_7_9,
                    sh_7_10,
                    sh_7_11,
                    sh_7_12,
                    sh_7_13,
                    sh_7_14,
                    sh_8_0,
                    sh_8_1,
                    sh_8_2,
                    sh_8_3,
                    sh_8_4,
                    sh_8_5,
                    sh_8_6,
                    sh_8_7,
                    sh_8_8,
                    sh_8_9,
                    sh_8_10,
                    sh_8_11,
                    sh_8_12,
                    sh_8_13,
                    sh_8_14,
                    sh_8_15,
                    sh_8_16,
                ],
                dim=-1,
            )


# In[9]:


class TensorLayerNorm(nn.Module):
    """
    Layer normalization for high-degree steerable features (tensors).

    Applies normalization independently to each degree component of the tensor features.
    Uses max-min normalization within each degree component.

    Args:
        hidden_channels (int): Dimension of the feature channels.
        trainable (bool): Whether the scaling weight is learnable.
        lmax (int, optional): Maximum degree (lmax) of the tensor features. Defaults to 1.
    """
    def __init__(self, hidden_channels, trainable, lmax=1, **kwargs):
        super(TensorLayerNorm, self).__init__()

        self.hidden_channels = hidden_channels
        self.eps = 1e-8
        self.lmax = lmax

        weight = torch.ones(self.hidden_channels)
        if trainable:
            self.register_parameter("weight", nn.Parameter(weight))
        else:
            self.register_buffer("weight", weight)

        self.reset_parameters()

    def reset_parameters(self):
        weight = torch.ones(self.hidden_channels)
        self.weight.data.copy_(weight)


    def max_min_norm(self, tensor):
        # Based on VisNet (https://www.nature.com/articles/s41467-023-43720-2)
        dist = torch.sqrt(torch.sum(tensor**2, dim=1, keepdim=True)+self.eps)
        # assert not torch.any(torch.isnan(dist)), f"dist"
        if (dist == 0).all():
            return torch.zeros_like(tensor)

        direct = tensor / dist

        # assert not torch.any(torch.isnan(direct)), f"direct"
        
        max_val, _ = torch.max(dist, dim=-1)
        min_val, _ = torch.min(dist, dim=-1)
        delta = (max_val - min_val).view(-1)
        # assert not torch.any(torch.isnan(delta)), f"max-min"
        delta = torch.where(delta < self.eps, torch.ones_like(delta), delta)
        # assert not torch.any(torch.isnan(delta)), f"delta"
        dist = (dist - min_val.view(-1, 1, 1)) / delta.view(-1, 1, 1)
        # assert not torch.any(torch.isnan(dist)), f"norm_dist"
        return F.silu(dist) * direct

    def forward(self, tensor):
        try:
            split_sizes = get_split_sizes_from_lmax(self.lmax)
        except ValueError as e:
            raise ValueError(f"TensorLayerNorm received unsupported feature dimension {tensor.shape[1]}: {str(e)}") from e

        # Split the vector into parts
        vec_parts = torch.split(tensor, split_sizes, dim=1)

        # Normalize each part separately
        normalized_parts = [self.max_min_norm(part) for part in vec_parts]

        # Concatenate the normalized parts
        normalized_vec = torch.cat(normalized_parts, dim=1)

        # Apply weight
        return normalized_vec * self.weight.unsqueeze(0).unsqueeze(0)


# In[10]:


class Distance(nn.Module):
    """
    Compute edge distances and vectors between nodes within a cutoff radius.

    Uses torch_cluster.radius_graph to find neighbors.

    Args:
        cutoff (float): Cutoff distance for finding neighbors.
        max_num_neighbors (int, optional): Maximum number of neighbors to consider for each node. Defaults to 32.
        loop (bool, optional): Whether to include self-loops in the graph. Defaults to True.
        direction (str, optional): Direction of edge vectors ('source_to_target' or 'target_to_source').
                                   Defaults to "source_to_target".
    """
    def __init__(self, cutoff, max_num_neighbors=32, loop=True, direction="source_to_target"):
        super(Distance, self).__init__()
        if direction not in ["source_to_target", "target_to_source"]:
            raise ValueError(f"Unknown direction '{direction}'. Choose 'source_to_target' or 'target_to_source'.")
        self.direction = direction
        self.cutoff = cutoff
        self.max_num_neighbors = max_num_neighbors
        self.loop = loop

    def forward(self, pos, batch):
        edge_index = radius_graph(pos, r=self.cutoff, batch=batch, loop=self.loop,
                                  max_num_neighbors=self.max_num_neighbors)
        if self.direction == "source_to_target":
            # keep as is
            edge_vec = pos[edge_index[0]] - pos[edge_index[1]]
        else:
            edge_vec = pos[edge_index[0]] - pos[edge_index[1]]

        if self.loop:
            mask = edge_index[0] != edge_index[1]
            edge_weight = torch.zeros(edge_vec.size(0), device=edge_vec.device)
            edge_weight[mask] = torch.norm(edge_vec[mask], dim=-1)
        else:
            edge_weight = torch.norm(edge_vec, dim=-1)

        edge_weight=edge_weight.clamp(min=1e-8)

        return edge_index, edge_weight, edge_vec


# In[11]:


class NodeInit(MessagePassing):
    """
    Node initialization layer for message passing networks.

    Initializes scalar node features based on atom types and their local environment
    using message passing. Implements Eq. 1 and 2 from the GotenNet paper.

    Args:
        hidden_channels (Union[int, List[int]]): Dimension of hidden channels. If a list, defines MLP layers.
        num_rbf (int): Number of radial basis functions used for edge features.
        cutoff (float): Cutoff distance for interactions.
        max_z (int, optional): Maximum atomic number for embedding lookup. Defaults to 100.
        activation (Callable, optional): Activation function. Defaults to F.silu.
        proj_ln (str, optional): Type of layer normalization for projection ('layer' or ''). Defaults to ''.
        weight_init (Callable, optional): Weight initialization function. Defaults to nn.init.xavier_uniform_.
        bias_init (Callable, optional): Bias initialization function. Defaults to nn.init.zeros_.
    """
    def __init__(
        self,
        hidden_channels,
        num_rbf,
        cutoff,
        max_z=100,
        activation=F.silu,
        proj_ln='',
        weight_init=nn.init.xavier_uniform_,
        bias_init=nn.init.zeros_,
        linear_dropout=0.0,
    ):
        super(NodeInit, self).__init__(aggr="add")
        if type(hidden_channels) == int:
            hidden_channels = [hidden_channels]

        last_channel = hidden_channels[-1]
        self.A_nbr = nn.Embedding(max_z, last_channel)
        self.W_ndp = MLP(
            [num_rbf] + [last_channel], activation=None, norm='', weight_init=weight_init,
            bias_init=bias_init, last_activation=None, dropout=linear_dropout
        )

        self.W_nrd_nru = MLP(
            [2*last_channel] + hidden_channels, activation=activation, norm=proj_ln,
            weight_init=weight_init, bias_init=bias_init, last_activation=None, dropout=linear_dropout
        )
        self.cutoff = CosineCutoff(cutoff)
        self.reset_parameters()

    def reset_parameters(self):
        self.A_nbr.reset_parameters()
        self.W_ndp.reset_parameters()
        self.W_nrd_nru.reset_parameters()

    def forward(self, z, h, edge_index, r0_ij, varphi_r0_ij):
        # remove self loops
        mask = edge_index[0] != edge_index[1]
        if not mask.all():
            edge_index = edge_index[:, mask]
            r0_ij = r0_ij[mask]
            varphi_r0_ij = varphi_r0_ij[mask]

        h_src = self.A_nbr(z)
        phi_r0_ij = self.cutoff(r0_ij)
        r0_ij_feat = self.W_ndp(varphi_r0_ij) * phi_r0_ij.view(-1, 1)

        # propagate_type: (h_src: Tensor, r0_ij_feat:Tensor)
        m_i = self.propagate(edge_index, h_src=h_src, r0_ij_feat=r0_ij_feat, size=None)
        return self.W_nrd_nru(torch.cat([h, m_i], dim=1))

    def message(self, h_src_j, r0_ij_feat):
        return h_src_j * r0_ij_feat


# In[12]:


class EdgeInit(MessagePassing):
    """
    Edge initialization layer for message passing networks.

    Initializes scalar edge features based on connected node features and radial basis functions.
    Implements Eq. 3 from the GotenNet paper.

    Args:
        num_rbf (int): Number of radial basis functions.
        hidden_channels (int): Dimension of hidden channels (must match node features).
        activation (Callable, optional): Activation function (currently unused). Defaults to None.
    """
    def __init__(
        self,
        num_rbf,
        hidden_channels,
        activation=None
    ):
        super(EdgeInit, self).__init__(aggr=None)
        self.W_erp = nn.Linear(num_rbf, hidden_channels)
        self.activation = activation
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W_erp.weight)
        self.W_erp.bias.data.fill_(0)

    def forward(self, edge_index, phi_r0_ij, h):
        # propagate_type: (h: Tensor, phi_r0_ij: Tensor)
        out = self.propagate(edge_index, h=h, phi_r0_ij=phi_r0_ij)
        return out

    def message(self, h_i, h_j, phi_r0_ij):
        return (h_i + h_j) * self.W_erp(phi_r0_ij)

    def aggregate(self, features, index):
        # no aggregate
        return features


# In[13]:


class GATA(MessagePassing):
    def __init__(
        self,
        n_atom_basis: int,
        activation: Callable,
        weight_init: Callable = nn.init.xavier_uniform_,
        bias_init: Callable = nn.init.zeros_,
        aggr: str = "add",
        node_dim: int = 0,
        epsilon: float = 1e-7,
        layer_norm: str = "",
        steerable_norm: str = "",
        cutoff: float = 5.0,
        num_heads: int = 8,
        dropout: float = 0.0,
        edge_updates: Union[bool, str] = True,
        last_layer: bool = False,
        scale_edge: bool = True,
        evec_dim: Optional[int] = None,
        emlp_dim: Optional[int] = None,
        sep_htr: bool = True,
        sep_dir: bool = True,
        sep_tensor: bool = True,
        lmax: int = 2,
        edge_ln: str = "",
        linear_dropout: float=0.0,
    ):
        """
        Graph Attention Transformer Architecture.

        Args:
            n_atom_basis: Number of features to describe atomic environments.
            activation: Activation function to be used. If None, no activation function is used.
            weight_init: Weight initialization function.
            bias_init: Bias initialization function.
            aggr: Aggregation method ('add', 'mean' or 'max').
            node_dim: The axis along which to aggregate.
            epsilon: Small constant for numerical stability.
            layer_norm: Type of layer normalization to use.
            steerable_norm: Type of steerable normalization to use.
            cutoff: Cutoff distance for interactions.
            num_heads: Number of attention heads.
            dropout: Dropout probability.
            edge_updates: Whether to update edge features.
            last_layer: Whether this is the last layer.
            scale_edge: Whether to scale edge features.
            evec_dim: Dimension of edge vector features.
            emlp_dim: Dimension of edge MLP features.
            sep_htr: Whether to separate vector features.
            sep_dir: Whether to separate direction features.
            sep_tensor: Whether to separate tensor features.
            lmax: Maximum angular momentum.
        """
        super(GATA, self).__init__(aggr=aggr, node_dim=node_dim)
        self.sep_htr = sep_htr
        self.epsilon = epsilon
        self.last_layer = last_layer
        self.edge_updates = edge_updates
        self.scale_edge = scale_edge
        self.activation = activation
        self.sep_dir = sep_dir
        self.sep_tensor = sep_tensor

        # Parse edge update configuration
        update_info = {
            "gated": False,
            "rej": True,
            "mlp": False,
            "mlpa": False,
            "lin_w": 0,
            "lin_ln": 0,
        }

        update_parts = edge_updates.split("_") if isinstance(edge_updates, str) else []
        allowed_parts = [
            "gated",
            "gatedt",
            "norej",
            "norm",
            "mlp",
            "mlpa",
            "act",
            "linw",
            "linwa",
            "ln",
            "postln",
        ]

        if not all([part in allowed_parts for part in update_parts]):
            raise ValueError(
                f"Invalid edge update parts. Allowed parts are {allowed_parts}"
            )

        if "gated" in update_parts:
            update_info["gated"] = "gated"
        if "gatedt" in update_parts:
            update_info["gated"] = "gatedt"
        if "act" in update_parts:
            update_info["gated"] = "act"
        if "norej" in update_parts:
            update_info["rej"] = False
        if "mlp" in update_parts:
            update_info["mlp"] = True
        if "mlpa" in update_parts:
            update_info["mlpa"] = True
        if "linw" in update_parts:
            update_info["lin_w"] = 1
        if "linwa" in update_parts:
            update_info["lin_w"] = 2
        if "ln" in update_parts:
            update_info["lin_ln"] = 1
        if "postln" in update_parts:
            update_info["lin_ln"] = 2

        self.update_info = update_info

        self.dropout = dropout
        self.n_atom_basis = n_atom_basis
        self.lmax = lmax

        # Calculate multiplier based on configuration
        multiplier = 3
        if self.sep_dir:
            multiplier += lmax - 1
        if self.sep_tensor:
            multiplier += lmax - 1
        self.multiplier = multiplier

        # Initialize layers
        InitDense = partial(Dense, weight_init=weight_init, bias_init=bias_init)

        # Implementation of gamma_s function
        self.gamma_s = nn.Sequential(
            InitDense(n_atom_basis, n_atom_basis, activation=activation, dropout=linear_dropout),
            InitDense(n_atom_basis, multiplier * n_atom_basis, activation=None),
        )

        self.num_heads = num_heads

        # Query and key transformations
        self.W_q = InitDense(n_atom_basis, n_atom_basis, activation=None)
        self.W_k = InitDense(n_atom_basis, n_atom_basis, activation=None)

        # Value transformation
        self.gamma_v = nn.Sequential(
            InitDense(n_atom_basis, n_atom_basis, activation=activation, dropout=linear_dropout),
            InitDense(n_atom_basis, multiplier * n_atom_basis, activation=None),
        )

        # Edge feature transformations
        self.W_re = InitDense(
            n_atom_basis,
            n_atom_basis,
            activation=activation,
        )

        # Initialize MLP for edge updates
        InitMLP = partial(MLP, weight_init=weight_init, bias_init=bias_init)

        self.edge_vec_dim = n_atom_basis if evec_dim is None else evec_dim
        self.edge_mlp_dim = n_atom_basis if emlp_dim is None else emlp_dim

        if not self.last_layer and self.edge_updates:
            if self.update_info["mlp"] or self.update_info["mlpa"]:
                dims = [n_atom_basis, self.edge_mlp_dim, n_atom_basis]
            else:
                dims = [n_atom_basis, n_atom_basis]

            self.gamma_t = InitMLP(
                dims,
                activation=activation,
                last_activation=None if self.update_info["mlp"] else self.activation,
                norm=edge_ln,
                dropout=linear_dropout
            )

            self.W_vq = InitDense(
                n_atom_basis, self.edge_vec_dim, activation=None, bias=False
            )

            if self.sep_htr:
                self.W_vk = nn.ModuleList(
                    [
                        InitDense(
                            n_atom_basis, self.edge_vec_dim, activation=None, bias=False
                        )
                        for _i in range(self.lmax)
                    ]
                )
            else:
                self.W_vk = InitDense(
                    n_atom_basis, self.edge_vec_dim, activation=None, bias=False
                )

            modules = []
            if self.update_info["lin_w"] > 0:
                if self.update_info["lin_ln"] == 1:
                    modules.append(nn.LayerNorm(self.edge_vec_dim))
                if self.update_info["lin_w"] % 10 == 2:
                    modules.append(self.activation)

                self.W_edp = InitDense(
                    self.edge_vec_dim,
                    n_atom_basis,
                    activation=None,
                    norm="layer" if self.update_info["lin_ln"] == 2 else "",
                )

                modules.append(self.W_edp)

            if self.update_info["gated"] == "gatedt":
                modules.append(nn.Tanh())
            elif self.update_info["gated"] == "gated":
                modules.append(nn.Sigmoid())
            elif self.update_info["gated"] == "act":
                modules.append(nn.SiLU())
            self.gamma_w = nn.Sequential(*modules)

        # Cutoff function
        self.cutoff = CosineCutoff(cutoff)
        self._alpha = None

        # Spatial filter
        self.W_rs = InitDense(
            n_atom_basis,
            n_atom_basis * self.multiplier,
            activation=None,
        )

        # Normalization layers
        self.layernorm_ = layer_norm
        self.steerable_norm_ = steerable_norm
        self.layernorm = (
            nn.LayerNorm(n_atom_basis) if layer_norm != "" else nn.Identity()
        )
        self.tensor_layernorm = (
            TensorLayerNorm(n_atom_basis, trainable=False, lmax=self.lmax)
            if steerable_norm != ""
            else nn.Identity()
        )

        self.reset_parameters()

    def reset_parameters(self):
        """Reset all learnable parameters of the module."""
        if self.layernorm_:
            self.layernorm.reset_parameters()

        if self.steerable_norm_:
            self.tensor_layernorm.reset_parameters()

        for l in self.gamma_s:
            l.reset_parameters()

        self.W_q.reset_parameters()
        self.W_k.reset_parameters()

        for l in self.gamma_v:
            l.reset_parameters()

        self.W_rs.reset_parameters()

        if not self.last_layer and self.edge_updates:
            self.gamma_t.reset_parameters()
            self.W_vq.reset_parameters()

            if self.sep_htr:
                for w in self.W_vk:
                    w.reset_parameters()
            else:
                self.W_vk.reset_parameters()

            if self.update_info["lin_w"] > 0:
                self.W_edp.reset_parameters()

    @staticmethod
    def vector_rejection(rep: Tensor, rl_ij: Tensor) -> Tensor:
        """
        Compute the vector rejection of vec onto rl_ij.

        Args:
            rep: Input tensor representation [num_edges, (L_max ** 2) - 1, hidden_dims]
            rl_ij: High-degree steerable feature tensor [num_edges, (L_max ** 2) - 1, 1]

        Returns:
            The component of vec orthogonal to rl_ij
        """
        vec_proj = (rep * rl_ij.unsqueeze(2)).sum(dim=1, keepdim=True)
        return rep - vec_proj * rl_ij.unsqueeze(2)

    def forward(
        self,
        edge_index: Tensor,
        h: Tensor,
        X: Tensor,
        rl_ij: Tensor,
        t_ij: Tensor,
        r_ij: Tensor,
        n_edges: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Compute interaction output for the GATA layer.

        This method processes node and edge features through the attention mechanism
        and updates both scalar and high-degree steerable features.

        Args:
            edge_index: Tensor describing graph connectivity [2, num_edges]
            h: Scalar input values [num_nodes, 1, hidden_dims]
            X: High-degree steerable features [num_nodes, (L_max ** 2) - 1, hidden_dims]
            rl_ij: Edge tensor representation [num_nodes, (L_max ** 2) - 1, 1]
            t_ij: Edge scalar features [num_nodes, 1, hidden_dims]
            r_ij: Edge scalar distance [num_nodes, 1]
            n_edges: Number of edges per node [num_edges, 1]

        Returns:
            Tuple containing:
                - Updated scalar values [num_nodes, 1, hidden_dims]
                - Updated high-degree steerable features [num_nodes, (L_max ** 2) - 1, hidden_dims]
                - Updated edge features [num_edges, 1, hidden_dims]
        """
        h = self.layernorm(h)
        X = self.tensor_layernorm(X)

        # assert not torch.any(torch.isnan(h)), f"gata_layernorm_h"
        # assert not torch.any(torch.isnan(X)), f"gata_layernorm_X"

        q = self.W_q(h).reshape(-1, self.num_heads, self.n_atom_basis // self.num_heads)
        k = self.W_k(h).reshape(-1, self.num_heads, self.n_atom_basis // self.num_heads)

        # inter-atomic
        x = self.gamma_s(h)
        v = self.gamma_v(h)
        t_ij_attn = self.W_re(t_ij)
        t_ij_filter = self.W_rs(t_ij)

        # propagate_type: (x: Tensor, q:Tensor, k:Tensor, v:Tensor, X: Tensor,
        #                  t_ij_filter: Tensor, t_ij_attn: Tensor, r_ij: Tensor,
        #                  rl_ij: Tensor, n_edges: Tensor)
        d_h, d_X = self.propagate(
            edge_index=edge_index,
            x=x,
            q=q,
            k=k,
            v=v,
            X=X,
            t_ij_filter=t_ij_filter,
            t_ij_attn=t_ij_attn,
            r_ij=r_ij,
            rl_ij=rl_ij,
            n_edges=n_edges,
        )

        # assert not torch.any(torch.isnan(d_h)), f"gata_propagate_h"
        # assert not torch.any(torch.isnan(d_X)), f"gata_propagate_X"

        h = h + d_h
        X = X + d_X

        if not self.last_layer and self.edge_updates:
            X_htr = X

            EQ = self.W_vq(X_htr)
            if self.sep_htr:
                X_split = torch.split(
                    X_htr, get_split_sizes_from_lmax(self.lmax), dim=1
                )
                EK = torch.concat(
                    [w(X_split[i]) for i, w in enumerate(self.W_vk)], dim=1
                )
            else:
                EK = self.W_vk(X_htr)

            # edge_updater_type: (EQ: Tensor, EK:Tensor, rl_ij: Tensor, t_ij: Tensor)
            dt_ij = self.edge_updater(edge_index, EQ=EQ, EK=EK, rl_ij=rl_ij, t_ij=t_ij)
            t_ij = t_ij + dt_ij
            self._alpha = None
            return h, X, t_ij

        self._alpha = None
        return h, X, t_ij

    def message(
        self,
        edge_index: Tensor,
        x_j: Tensor,
        q_i: Tensor,
        k_j: Tensor,
        v_j: Tensor,
        X_j: Tensor,
        t_ij_filter: Tensor,
        t_ij_attn: Tensor,
        r_ij: Tensor,
        rl_ij: Tensor,
        n_edges: Tensor,
        index: Tensor,
        ptr: OptTensor,
        dim_size: Optional[int],
    ) -> Tuple[Tensor, Tensor]:
        """
        Compute messages from source nodes to target nodes.

        This method implements the message passing mechanism for the GATA layer,
        combining attention-based and spatial filtering approaches.

        Args:
            edge_index: Edge connectivity tensor [2, num_edges]
            x_j: Source node features [num_edges, 1, hidden_dims]
            q_i: Target node query features [num_edges, num_heads, hidden_dims // num_heads]
            k_j: Source node key features [num_edges, num_heads, hidden_dims // num_heads]
            v_j: Source node value features [num_edges, num_heads, hidden_dims * multiplier // num_heads]
            X_j: Source node high-degree steerable features [num_edges, (L_max ** 2) - 1, hidden_dims]
            t_ij_filter: Edge scalar filter features [num_edges, 1, hidden_dims]
            t_ij_attn: Edge attention filter features [num_edges, 1, hidden_dims]
            r_ij: Edge scalar distance [num_edges, 1]
            rl_ij: Edge tensor representation [num_edges, (L_max ** 2) - 1, 1]
            n_edges: Number of edges per node [num_edges, 1]
            index: Index tensor for scatter operation
            ptr: Pointer tensor for scatter operation
            dim_size: Dimension size for scatter operation

        Returns:
            Tuple containing:
                - Scalar updates dh [num_edges, 1, hidden_dims]
                - High-degree steerable updates dX [num_edges, (L_max ** 2) - 1, hidden_dims]
        """
        # Reshape attention features
        t_ij_attn = t_ij_attn.reshape(
            -1, self.num_heads, self.n_atom_basis // self.num_heads
        )

        # assert not torch.any(torch.isnan(t_ij_attn)), f"t_ij_attn"

        # Compute attention scores
        attn = (q_i * k_j * t_ij_attn).sum(dim=-1, keepdim=True)
        # attn_max = scatter(attn, index, dim=0, reduce="max")
        # attn_max = attn_max[index]
        # attn = attn-attn_max
        attn = softmax(attn, index, ptr, dim_size)

        # assert not torch.any(torch.isnan(attn)), f"attn"
        
        # Normalize the attention scores
        if self.scale_edge:
            norm = torch.sqrt(n_edges.reshape(-1, 1, 1)) / np.sqrt(self.n_atom_basis)
        else:
            norm = 1.0 / np.sqrt(self.n_atom_basis)

        attn = attn * norm
        self._alpha = attn
        attn = F.dropout(attn, p=self.dropout, training=self.training)

        # Apply attention to values
        sea_ij = attn * v_j.reshape(
            -1, self.num_heads, (self.n_atom_basis * self.multiplier) // self.num_heads
        )
        sea_ij = sea_ij.reshape(-1, 1, self.n_atom_basis * self.multiplier)

        # assert not torch.any(torch.isnan(sea_ij)), f"sea_ij"

        # Apply spatial filter
        spatial_attn = (
            t_ij_filter.unsqueeze(1)
            * x_j
            * self.cutoff(r_ij.unsqueeze(-1).unsqueeze(-1))
        )

        # assert not torch.any(torch.isnan(spatial_attn)), f"spatial_attn"

        # Combine attention and spatial components
        outputs = spatial_attn + sea_ij

        # Split outputs into components
        components = torch.split(outputs, self.n_atom_basis, dim=-1)

        o_s_ij = components[0]
        components = components[1:]

        # Process direction components if enabled
        if self.sep_dir:
            o_d_l_ij, components = components[: self.lmax], components[self.lmax :]
            rl_ij_split = split_to_components(rl_ij[..., None], self.lmax, dim=1)
            dir_comps = [rl_ij_split[i] * o_d_l_ij[i] for i in range(self.lmax)]
            dX_R = torch.cat(dir_comps, dim=1)
        else:
            o_d_ij, components = components[0], components[1:]
            dX_R = o_d_ij * rl_ij[..., None]

        # Process tensor components if enabled
        if self.sep_tensor:
            o_t_l_ij = components[: self.lmax]
            X_j_split = split_to_components(X_j, self.lmax, dim=1)
            tensor_comps = [X_j_split[i] * o_t_l_ij[i] for i in range(self.lmax)]
            dX_X = torch.cat(tensor_comps, dim=1)
        else:
            o_t_ij = components[0]
            dX_X = o_t_ij * X_j

        # Combine components
        dX = dX_R + dX_X
        return o_s_ij, dX

    def edge_update(
        self, EQ_i: Tensor, EK_j: Tensor, rl_ij: Tensor, t_ij: Tensor
    ) -> Tensor:
        """
        Update edge features based on node features.

        This method computes updates to edge features by combining information from
        source and target nodes' high-degree steerable features, potentially applying
        vector rejection.

        Args:
            EQ_i: Source node high-degree steerable features [num_edges, (L_max ** 2) - 1, hidden_dims]
            EK_j: Target node high-degree steerable features [num_edges, (L_max ** 2) - 1, hidden_dims]
            rl_ij: Edge tensor representation [num_edges, (L_max ** 2) - 1, 1]
            t_ij: Edge scalar features [num_edges, 1, hidden_dims]

        Returns:
            Updated edge features [num_edges, 1, hidden_dims]
        """
        if self.sep_htr:
            EQ_i_split = split_to_components(EQ_i, self.lmax, dim=1)
            EK_j_split = split_to_components(EK_j, self.lmax, dim=1)
            rl_ij_split = split_to_components(rl_ij, self.lmax, dim=1)

            pairs = []
            for l in range(len(EQ_i_split)):
                if self.update_info["rej"]:
                    EQ_i_l = self.vector_rejection(EQ_i_split[l], rl_ij_split[l])
                    EK_j_l = self.vector_rejection(EK_j_split[l], -rl_ij_split[l])
                else:
                    EQ_i_l = EQ_i_split[l]
                    EK_j_l = EK_j_split[l]
                pairs.append((EQ_i_l, EK_j_l))
        elif not self.update_info["rej"]:
            pairs = [(EQ_i, EK_j)]
        else:
            EQr_i = self.vector_rejection(EQ_i, rl_ij)
            EKr_j = self.vector_rejection(EK_j, -rl_ij)
            pairs = [(EQr_i, EKr_j)]

        # Compute edge weights
        w_ij = None
        for el in pairs:
            EQ_i_l, EK_j_l = el
            w_l = (EQ_i_l * EK_j_l).sum(dim=1)
            if w_ij is None:
                w_ij = w_l
            else:
                w_ij = w_ij + w_l

        # w_ij=w_ij/((self.lmax+1)**2-1)

        return self.gamma_t(t_ij) * self.gamma_w(w_ij)

    def aggregate(
        self,
        features: Tuple[Tensor, Tensor],
        index: Tensor,
        ptr: Optional[Tensor],
        dim_size: Optional[int],
    ) -> Tuple[Tensor, Tensor]:
        """
        Aggregate messages from source nodes to target nodes.

        This method implements the aggregation step of message passing, combining
        messages from neighboring nodes according to the specified aggregation method.

        Args:
            features: Tuple of scalar and vector features (h, X)
            index: Index tensor for scatter operation
            ptr: Pointer tensor for scatter operation
            dim_size: Dimension size for scatter operation

        Returns:
            Tuple containing:
                - Aggregated scalar features [num_nodes, 1, hidden_dims]
                - Aggregated high-degree steerable features [num_nodes, (L_max ** 2) - 1, hidden_dims]
        """
        h, X = features
        h = scatter(h, index, dim=self.node_dim, dim_size=dim_size, reduce=self.aggr)
        X = scatter(X, index, dim=self.node_dim, dim_size=dim_size, reduce=self.aggr)
        return h, X

    def update(self, inputs: Tuple[Tensor, Tensor]) -> Tuple[Tensor, Tensor]:
        """
        Update node features with aggregated messages.

        This method implements the update step of message passing. In this implementation,
        it simply passes through the aggregated features without additional processing.

        Args:
            inputs: Tuple of aggregated scalar and high-degree steerable features

        Returns:
            Tuple containing:
                - Updated scalar features [num_nodes, 1, hidden_dims]
                - Updated high-degree steerable features [num_nodes, (L_max ** 2) - 1, hidden_dims]
        """
        return inputs


# In[14]:


class EQFF(nn.Module):
    """
    Equivariant Feed-Forward (EQFF) Network for mixing atom features.

    This module facilitates efficient channel-wise interaction while maintaining equivariance.
    It separates scalar and high-degree steerable features, allowing for specialized processing
    of each feature type before combining them with non-linear mappings as described in the paper:

    EQFF(h, X^(l)) = (h + m_1, X^(l) + m_2 * (X^(l)W_{vu}))
    where m_1, m_2 = split_2(gamma_{m}(||X^(l)W_{vu}||_2, h))
    """

    def __init__(
        self,
        n_atom_basis: int,
        activation: Callable,
        lmax: int,
        epsilon: float = 1e-8,
        weight_init: Callable = nn.init.xavier_uniform_,
        bias_init: Callable = nn.init.zeros_,
        linear_dropout: float=0.0,
    ):
        """
        Initialize EQFF module.

        Args:
            n_atom_basis: Number of features to describe atomic environments.
            activation: Activation function. If None, no activation function is used.
            lmax: Maximum angular momentum.
            epsilon: Stability constant added in norm to prevent numerical instabilities.
            weight_init: Weight initialization function.
            bias_init: Bias initialization function.
        """
        super(EQFF, self).__init__()
        self.lmax = lmax
        self.n_atom_basis = n_atom_basis
        self.epsilon = epsilon

        InitDense = partial(Dense, weight_init=weight_init, bias_init=bias_init)

        context_dim = 2 * n_atom_basis
        out_size = 2

        # gamma_m implementation
        self.gamma_m = nn.Sequential(
            InitDense(context_dim, n_atom_basis, activation=activation, dropout=linear_dropout),
            InitDense(n_atom_basis, out_size * n_atom_basis, activation=None),
        )

        self.W_vu = InitDense(n_atom_basis, n_atom_basis, activation=None, bias=False)

    def reset_parameters(self):
        """Reset all learnable parameters of the module."""
        self.W_vu.reset_parameters()
        for l in self.gamma_m:
            l.reset_parameters()

    def forward(self, h: Tensor, X: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Compute intraatomic mixing.

        Args:
            h: Scalar input values, [num_nodes, 1, hidden_dims].
            X: High-degree steerable features, [num_nodes, (L_max ** 2) - 1, hidden_dims].

        Returns:
            Tuple of updated scalar values and high-degree steerable features,
            each of shape [num_nodes, 1, hidden_dims] and [num_nodes, (L_max ** 2) - 1, hidden_dims].
        """
        X_p = self.W_vu(X)
        # assert not torch.any(torch.isnan(X_p)), f"W_vu"
        # Compute norm of X_V with numerical stability
        X_pn = torch.sqrt(torch.sum(X_p**2, dim=-2, keepdim=True)+self.epsilon)
        # X_pn = X_pn.clamp(min=self.epsilon)
        #X_dir = X_p/X_pn
        #assert not torch.any(torch.isnan(X_dir)), f"X_dir"
        # Concatenate features for context
        channel_context = [h, X_pn]
        ctx = torch.cat(channel_context, dim=-1)

        # Apply gamma_m transformation
        x = self.gamma_m(ctx)
        # assert not torch.any(torch.isnan(x)), f"gamma_m"

        # Split output into scalar and vector components
        m1, m2 = torch.split(x, self.n_atom_basis, dim=-1)
        dX_intra = m2 * X_p
        
        # assert not torch.any(torch.isnan(dX_intra)), f"dX_intra"

        # Update features with residual connections
        h = h + m1
        X = X + dX_intra

        return h, X


# In[15]:


class GotenNet(nn.Module):
    """
    Graph Attention Transformer Network for atomic systems.

    GotenNet processes and updates two types of node features (invariant and steerable)
    and edge features (invariant) through three main mechanisms:

    1. GATA (Graph Attention Transformer Architecture): A degree-wise attention-based
       message passing layer that updates both invariant and steerable features while
       preserving equivariance.
    2. HTR (Hierarchical Tensor Refinement): Updates edge features across degrees with
       inner products of steerable features.
    3. EQFF (Equivariant Feed-Forward): Further processes both types of node features
       while maintaining equivariance.
    """

    def __init__(
        self,
        n_atom_basis: int = 128,
        n_interactions: int = 8,
        n_rbf: int = 32,
        cutoff: float = 5.0,
        max_z: int = 100,
        epsilon: float = 1e-8,
        layernorm: str = "",
        steerable_norm: str = "",
        num_heads: int = 8,
        attn_dropout: float = 0.0,
        edge_updates: Union[bool, str] = True,
        scale_edge: bool = True,
        lmax: int = 1,
        aggr: str = "add",
        evec_dim: Optional[int] = None,
        emlp_dim: Optional[int] = None,
        sep_htr: bool = True,
        sep_dir: bool = False,
        sep_tensor: bool = False,
        edge_ln: str = "",
        linear_dropout: float = 0.0
    ):
        """
        Initialize GotenNet model.

        Args:
            n_atom_basis: Number of features to describe atomic environments.
                This determines the size of each embedding vector; i.e. embeddings_dim.
            n_interactions: Number of interaction blocks.
            radial_basis: Layer for expanding interatomic distances in a basis set.
            n_rbf: Number of radial basis functions.
            cutoff_fn: Cutoff function.
            activation: Activation function.
            max_z: Maximum atomic number.
            epsilon: Stability constant added in norm to prevent numerical instabilities.
            weight_init: Weight initialization function.
            bias_init: Bias initialization function.
            max_num_neighbors: Maximum number of neighbors.
            layernorm: Type of layer normalization to use.
            steerable_norm: Type of steerable normalization to use.
            num_heads: Number of attention heads.
            attn_dropout: Dropout probability for attention.
            edge_updates: Whether to update edge features.
            scale_edge: Whether to scale edge features.
            lmax: Maximum angular momentum.
            aggr: Aggregation method ('add', 'mean' or 'max').
            evec_dim: Dimension of edge vector features.
            emlp_dim: Dimension of edge MLP features.
            sep_htr: Whether to separate vector features in interaction.
            sep_dir: Whether to separate direction features.
            sep_tensor: Whether to separate tensor features.
        """
        super(GotenNet, self).__init__()

        self.scale_edge = scale_edge
        
        weight_init=nn.init.xavier_uniform_
        bias_init=nn.init.zeros_

        activation=F.silu

        self.n_atom_basis = self.hidden_dim = n_atom_basis
        self.n_interactions = n_interactions
        self.cutoff = cutoff
        self.cutoff_fn = CosineCutoff(cutoff=cutoff)

        self.node_init = NodeInit(
            [self.hidden_dim, self.hidden_dim],
            n_rbf,
            self.cutoff,
            max_z=max_z,
            weight_init=weight_init,
            bias_init=bias_init,
            proj_ln="layer",
            activation=activation,
            linear_dropout=linear_dropout
        )

        self.edge_init = EdgeInit(n_rbf, self.hidden_dim)

        radial_basis = ExpNormalSmearing
        self.radial_basis = radial_basis(cutoff=self.cutoff, n_rbf=n_rbf)
        self.A_na = nn.Embedding(max_z, n_atom_basis, padding_idx=0)
        self.sphere = TensorInit(l=lmax)

        self.gata_list = nn.ModuleList(
            [
                GATA(
                    n_atom_basis=self.n_atom_basis,
                    activation=activation,
                    aggr=aggr,
                    weight_init=weight_init,
                    bias_init=bias_init,
                    layer_norm=layernorm,
                    steerable_norm=steerable_norm,
                    cutoff=self.cutoff,
                    epsilon=epsilon,
                    num_heads=num_heads,
                    dropout=attn_dropout,
                    edge_updates=edge_updates,
                    last_layer=(i == self.n_interactions - 1),
                    scale_edge=scale_edge,
                    evec_dim=evec_dim,
                    emlp_dim=emlp_dim,
                    sep_htr=sep_htr,
                    sep_dir=sep_dir,
                    sep_tensor=sep_tensor,
                    lmax=lmax,
                    edge_ln=edge_ln,
                    linear_dropout=linear_dropout
                )
                for i in range(self.n_interactions)
            ]
        )

        self.eqff_list = nn.ModuleList(
            [
                EQFF(
                    n_atom_basis=self.n_atom_basis,
                    activation=activation,
                    lmax=lmax,
                    epsilon=epsilon,
                    weight_init=weight_init,
                    bias_init=bias_init,
                    linear_dropout=linear_dropout
                )
                for i in range(self.n_interactions)
            ]
        )

        self.epsilon=epsilon

        self.scalar_norm=nn.ModuleList([nn.LayerNorm(self.n_atom_basis) for i in range(self.n_interactions*2)])
        self.tensor_norm=nn.ModuleList(
            [TensorLayerNorm(hidden_channels=self.n_atom_basis, trainable=True, lmax=lmax) for i in range(self.n_interactions*2)]
        )
        self.edge_norm=nn.ModuleList([nn.LayerNorm(self.n_atom_basis) for i in range(self.n_interactions)])

        self.reset_parameters()

    def reset_parameters(self):
        self.node_init.reset_parameters()
        self.edge_init.reset_parameters()
        for l in self.gata_list:
            l.reset_parameters()
        for l in self.eqff_list:
            l.reset_parameters()
        for l in self.tensor_norm:
            l.reset_parameters()

    def forward(
        self, atomic_numbers, edge_index, edge_diff, edge_vec
    ) -> Tuple[Tensor, Tensor]:
        """
        Compute atomic representations/embeddings.

        Args:
            atomic_numbers: Tensor of atomic numbers [num_nodes]
            edge_index: Tensor describing graph connectivity [2, num_edges]
            edge_diff: Tensor of edge distances [num_edges, 1]
            edge_vec: Tensor of edge direction vectors [num_edges, 3]

        Returns:
            Tuple containing:
                - Atomic representation [num_nodes, hidden_dims]
                - High-degree steerable features [num_nodes, (L_max ** 2) - 1, hidden_dims]
        """
        h = self.A_na(atomic_numbers)[:]
        # assert not torch.any(torch.isnan(h)), f"h_onehot"
        phi_r0_ij = self.radial_basis(edge_diff)

        h = self.node_init(atomic_numbers, h, edge_index, edge_diff, phi_r0_ij)
        # assert not torch.any(torch.isnan(h)), f"h_init"
        t_ij_init = self.edge_init(edge_index, phi_r0_ij, h)
        mask = edge_index[0] != edge_index[1]
        r0_ij = torch.norm(edge_vec[mask], dim=1).unsqueeze(1)
        r0_ij = r0_ij.clamp(min=self.epsilon)
        edge_vec[mask] = edge_vec[mask] / r0_ij

        rl_ij = self.sphere(edge_vec)

        equi_dim = ((self.sphere.l + 1) ** 2) - 1
        # count number of edges for each node
        num_edges = scatter(
            torch.ones_like(edge_diff), edge_index[0], dim=0, reduce="sum"
        )
        n_edges = num_edges[edge_index[0]]

        hs = h.shape
        X = torch.zeros((hs[0], equi_dim, hs[1]), device=h.device)
        h.unsqueeze_(1)
        t_ij = t_ij_init
        for _i, (gata, eqff) in enumerate(
            zip(self.gata_list, self.eqff_list, strict=False)
        ):
            h=self.scalar_norm[_i*2](h)
            X=self.tensor_norm[_i*2](X)
            # assert not torch.any(torch.isnan(h)), f"h_norm{_i}"
            # assert not torch.any(torch.isnan(X)), f"X_norm{_i}"
            h, X, t_ij = gata(
                edge_index,
                h,
                X,
                rl_ij=rl_ij,
                t_ij=t_ij,
                r_ij=edge_diff,
                n_edges=n_edges,
            )  # idx_i, idx_j, n_atoms, # , f_ij=f_ij
            # assert not torch.any(torch.isnan(h)), f"h_gata{_i}"
            # assert not torch.any(torch.isnan(X)), f"X_gata{_i}"
            h=self.scalar_norm[_i*2+1](h)
            X=self.tensor_norm[_i*2+1](X)
            h, X = eqff(h, X)
            t_ij_max=torch.max(torch.abs(t_ij))
            t_ij=t_ij/t_ij_max.clamp(min=1e-8)
            # assert not torch.any(torch.isnan(X)), f"X_eqff{_i}"
            

        h = h.squeeze(1)
        return h, X


# In[16]:


class GotenNetWrapper(GotenNet):
    """
    The wrapper around GotenNet for processing atomistic data.
    """

    def __init__(self, *args, max_num_neighbors=32, **kwargs):
        super(GotenNetWrapper, self).__init__(*args, **kwargs)

        self.distance = Distance(
            self.cutoff, max_num_neighbors=max_num_neighbors, loop=True
        )
        self.reset_parameters()

    def forward(self, inputs: Mapping[str, Tensor]) -> Tuple[Tensor, Tensor]:
        """
        Compute atomic representations/embeddings.

        Args:
            inputs: Dictionary of input tensors containing atomic_numbers, pos, batch,
                edge_index, r_ij, and dir_ij. Shape information:
                - atomic_numbers: [num_nodes]
                - pos: [num_nodes, 3]
                - batch: [num_nodes]
                - edge_index: [2, num_edges]

        Returns:
            Tuple containing:
                - Atomic representation [num_nodes, hidden_dims]
                - High-degree steerable features [num_nodes, (L_max ** 2) - 1, hidden_dims]
        """
        atomic_numbers, pos, batch = inputs.z, inputs.pos, inputs.batch
        edge_index, edge_diff, edge_vec = self.distance(pos, batch)
        return super().forward(atomic_numbers, edge_index, edge_diff, edge_vec)


# In[17]:


class GatedVectorHead(nn.Module):
    def __init__(self, n_atom_basis, activation):
        super(GatedVectorHead, self).__init__()

        self.n_atom_basis=n_atom_basis
        
        InitDense=partial(Dense)

        self.mix_tensors=InitDense(n_atom_basis, 2*n_atom_basis, activation=None, bias=False)
        self.scalar_net=nn.Sequential(
            InitDense(2*n_atom_basis, 2*n_atom_basis, activation=activation), 
            InitDense(2*n_atom_basis, n_atom_basis, activation=None)
        )
        self.vector_net=InitDense(n_atom_basis, 1, activation=None, bias=False)

        self.reset_parameters()

    def reset_parameters(self):
        self.mix_tensors.reset_parameters()
        for l in self.scalar_net:
            l.reset_parameters()
        self.vector_net.reset_parameters()

    def forward(self, h, X):
        #X=self.mix_tensors(X)
        #steerable_V, steerable_W=torch.split(X, self.n_atom_basis, dim=-1)
        
        #steerable_V_norm=torch.norm(steerable_V, dim=-2)
        #ctx=torch.cat([h, steerable_V_norm], dim=-1)
        #x=self.scalar_net(ctx)
        #gated_W=x.unsqueeze(-2)*steerable_W
        
        gated_W=X[:, :3, :]
        v_out=self.vector_net(gated_W)

        return v_out.squeeze()


# In[18]:


#ofile=open("debug.log", "w")

class GotenVector(nn.Module):
    def __init__(
        self,
        n_atom_basis=256,
        n_interactions=4,
        n_rbf=32,
        cutoff=5.0,
        max_z=100,
        num_heads=8,
        attn_dropout=0.1,
        edge_updates=True,
        lmax=1,
        aggr="add",
        scale_edge=False,
        sep_htr=True,
        sep_dir=True,
        sep_tensor=True,
        linear_dropout=0.0,
        max_num_neighbors=32,
    ):
        super().__init__()

        self.GotenNet=GotenNetWrapper(
            n_atom_basis=n_atom_basis,
            n_interactions=n_interactions,
            n_rbf=n_rbf,
            cutoff=cutoff,
            max_z=max_z,
            num_heads=num_heads,
            attn_dropout=attn_dropout,
            edge_updates=edge_updates,
            lmax=lmax,
            aggr=aggr,
            scale_edge=scale_edge,
            sep_htr=sep_htr,
            sep_dir=sep_dir,
            sep_tensor=sep_tensor,
            linear_dropout=linear_dropout,
            max_num_neighbors=max_num_neighbors,
        )

        self.vector_head=GatedVectorHead(n_atom_basis=n_atom_basis, activation=F.silu)

        self.reset_parameters()
    
    def reset_parameters(self):
        self.GotenNet.reset_parameters()
        self.vector_head.reset_parameters()

    def forward(self, data):
        batch=data.batch
        h, X=self.GotenNet(data)

        #print(h, file=ofile)
        #print(X, file=ofile)

        # assert not torch.any(torch.isnan(X)), f"X"
        
        v_out=self.vector_head(h, X)

        return v_out


# In[19]:


'''
model=GotenVector(
    n_atom_basis=256,
    n_interactions=10,
    n_rbf=32,
    cutoff=5.0,
    max_z=100,
    num_heads=8,
    attn_dropout=0.1,
    edge_updates=True,
    lmax=2,
    aggr="add",
    scale_edge=False,
    sep_htr=True,
    sep_dir=True,
    sep_tensor=True,
    linear_dropout=0.0,
    max_num_neighbors=32,
)

model.eval()

z=torch.tensor([8, 1, 2, 3])
pos=torch.tensor([[0.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0],
                  [0.0, 1.0, 1.0],
                  [1.0, 1.0, 1.0]])
data = Data(
    z=z.clone(),  # Node features
    pos=pos.clone(),  # Node positions
)

z1=torch.tensor([8, 1, 2, 3])
pos1=torch.tensor([[0.0, 0.0, 0.0],
                   [0.0, 1.0, 0.0],
                   [0.0, 1.0, 1.0],
                   [1.0, 1.0, 1.0]])
rot=o3.rand_matrix(1).squeeze()
pos1=pos@rot
data1 = Data(
    z=z1.clone(),  # Node features
    pos=pos1.clone(),  # Node positions
)

loader=DataLoader([data,data1],batch_size=2)
batch=next(iter(loader))

X=model(batch)
print(X[0:4]@rot)
print(X[4:8])
'''


# In[20]:


class GotenLightning(pl.LightningModule):
    def __init__(
        self,
        n_atom_basis=256,
        n_interactions=6,
        n_rbf=32,
        cutoff=5.0,
        max_z=100,
        num_heads=8,
        attn_dropout=0.1,
        edge_updates=True,
        lmax=2,
        aggr="add",
        scale_edge=False,
        sep_htr=True,
        sep_dir=True,
        sep_tensor=True,
        linear_dropout=0.0,
        max_num_neighbors=32,
        learning_rate: float=1e-4,
        warmup_epochs: int=0,
        max_epochs: int=1000,
    ):
        super().__init__()

        self.net=GotenVector(
            n_atom_basis=n_atom_basis,
            n_interactions=n_interactions,
            n_rbf=n_rbf,
            cutoff=cutoff,
            max_z=max_z,
            num_heads=num_heads,
            attn_dropout=attn_dropout,
            edge_updates=edge_updates,
            lmax=lmax,
            aggr=aggr,
            scale_edge=scale_edge,
            sep_htr=sep_htr,
            sep_dir=sep_dir,
            sep_tensor=sep_tensor,
            linear_dropout=linear_dropout,
            max_num_neighbors=max_num_neighbors,
        )
        self.save_hyperparameters()

    def _get_batch_size(self, batch):
        bsz=batch.batch.max().detach()+1
        return bsz.item()

    def _calculate_vector_loss(self, y_pred, y_true, batch):
        #print(y_pred)
        #print(y_pred, file=ofile)
        #if torch.any(torch.isnan(y_pred)):
        #    ofile.close()
        assert not torch.any(torch.isnan(y_pred)), f"y_pred"
        y_pred_sq_sum=torch.sum(y_pred*y_pred, dim=1)
        batch_pred_sq_sum=scatter(y_pred_sq_sum, batch, dim=0)
        batch_pred_norm=torch.sqrt(batch_pred_sq_sum)

        y_true_sq_sum=torch.sum(y_true*y_true, dim=1)
        batch_true_sq_sum=scatter(y_true_sq_sum, batch, dim=0)
        batch_true_norm=torch.sqrt(batch_true_sq_sum)

        y_mul_sum=torch.sum(y_pred*y_true, dim=1)
        batch_mul_sum=scatter(y_mul_sum, batch, dim=0)
        batch_cos=batch_mul_sum/(torch.clamp(batch_pred_norm*batch_true_norm, min=1e-8))
        batch_inner=1-batch_cos**2
        
        total_loss=batch_inner.mean()
        # assert not torch.any(torch.isnan(total_loss)), f"total_loss"
        return total_loss
    
    def step(self, batch):
        vectors_out=self.net(batch)
        
        vectors=batch.leftmost_vector
        vector_loss=self._calculate_vector_loss(vectors_out, vectors, batch.batch)

        #values=batch.leftmost_value
        #value_loss=self._calculate_value_loss(values_out, values)

        loss=vector_loss
        
        return loss
    
    def training_step(self, batch, batch_idx):
        bsz=self._get_batch_size(batch)
        loss=self.step(batch)
        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True, logger=True, sync_dist=True, batch_size=bsz)
        return loss

    def validation_step(self, batch, batch_idx):
        bsz=self._get_batch_size(batch)
        loss=self.step(batch)
        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True, logger=True, sync_dist=True, batch_size=bsz)
        return loss

    def test_step(self, batch, batch_idx):
        bsz=self._get_batch_size(batch)
        loss=self.step(batch)
        self.log("test_loss", loss, prog_bar=True, on_step=False, on_epoch=True, logger=True, sync_dist=True, batch_size=bsz)
        return loss

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        return self.net(batch)

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        return batch.to(device, non_blocking=True)

    def configure_optimizers(self):
        optimizer = torch.optim.RAdam(self.parameters(), lr=self.hparams.learning_rate, weight_decay=1e-2, decoupled_weight_decay=True)

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.8, 
            patience=5,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                'monitor': 'val_loss',
                "interval": "epoch", # The scheduler is updated at the end of each epoch
                "frequency": 1,
            },
        }


# In[21]:

'''
class HDF5Dataset(Dataset):
    def __init__(self, h5_path):
        self.h5_path = h5_path
        self.f = h5py.File(self.h5_path, 'r')
        # Open the file and load all data into memory
        # with h5py.File(self.h5_path, 'r') as f:
        #     self.pos = torch.from_numpy(f['pos'][:])
        #     self.z = torch.from_numpy(f['z'][:])
        #     self.leftmost_vector = torch.from_numpy(f['vec'][:])
        #     self.slices = torch.from_numpy(f['slices'][:])

    def __len__(self):
        # The number of graphs is the number of slices minus one
        return len(self.f['slices']) - 1

    def __getitem__(self, index):
        # Get the start and end slice for nodes
        start = self.f['slices'][index]
        end = self.f['slices'][index + 1]
        
        # Slice the data for the requested graph
        pos = torch.from_numpy(self.f['pos'][start:end])
        z = torch.from_numpy(self.f['z'][start:end])
        leftmost_vector = torch.from_numpy(self.f['vec'][start: end])
        
        # Edges are more complex to slice; this is a common way to do it
        # for PyG when graphs are combined (or use a different slicing method)
    
        return Data(z=z, pos=pos, leftmost_vector=leftmost_vector)
'''

class HDF5Dataset(Dataset):
    def __init__(self, h5_path):
        self.h5_path = h5_path
        self._file = None  # Placeholder for the file object

        # Open the file once just to get the length, then close it.
        # This is safe for the main process.
        with h5py.File(self.h5_path, 'r') as f:
            self._len = len(f['slices']) - 1

    def __len__(self):
        return self._len

    def __getitem__(self, index):
        # The file handle is opened here, in the worker process.
        # This ensures each worker has its own handle and avoids multiprocessing issues.
        if self._file is None:
            self._file = h5py.File(self.h5_path, 'r')

        # Get the start and end indices for the graph's nodes
        # Slicing the 'slices' dataset is efficient
        slices = self._file['slices']
        start = slices[index]
        end = slices[index + 1]

        # Slice the required data; only this part is read from disk
        pos = torch.from_numpy(self._file['pos'][start:end])
        z = torch.from_numpy(self._file['z'][start:end])
        leftmost_vector = torch.from_numpy(self._file['vec'][start:end])

        return Data(z=z, pos=pos, leftmost_vector=leftmost_vector)

# In[22]:


train_set=HDF5Dataset("/global/scratch/users/gwu59/T1xData/aug_leftmost/NewtonNet/composition_splits/train0.h5")
val_set=HDF5Dataset("/global/scratch/users/gwu59/T1xData/aug_leftmost/NewtonNet/composition_splits/val0.h5")
test_set=HDF5Dataset("/global/scratch/users/gwu59/T1xData/aug_leftmost/NewtonNet/composition_splits/test.h5")

print("Successfully read datasets")

train_loader=DataLoader(train_set, batch_size=64, shuffle=True, num_workers=14, pin_memory=True)
val_loader=DataLoader(val_set, batch_size=128, shuffle=False, num_workers=14, pin_memory=True)
test_loader=DataLoader(test_set, batch_size=128, shuffle=False, num_workers=14, pin_memory=True)

print("Successfully load datasets")


# In[ ]:


from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

val_losses = []

logger=CSVLogger("/global/scratch/users/gwu59/TrainLog/NewtonNet/vanilla_logs", name="Goten0")
early_stopping=EarlyStopping(monitor="val_loss", mode="min", patience=25)
model_checkpoint=ModelCheckpoint(monitor="val_loss", mode="min", save_top_k=1, filename="Goten-{epoch}-{val_loss}")

model=GotenLightning()
trainer=pl.Trainer(
    default_root_dir="/global/scratch/users/gwu59/TrainLog/NewtonNet/vanilla_logs/Goten0", 
    max_epochs=1000, 
    logger=logger, 
    callbacks=[early_stopping, model_checkpoint],
    gradient_clip_val=5.0,
    accelerator="gpu",
    devices=4,
    strategy="ddp_find_unused_parameters_true",
)
# 3. Fit the model
trainer.fit(model, train_loader, val_loader)

trainer.test(model, test_loader)

