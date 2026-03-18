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

from tqdm.notebook import tqdm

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
from torch_geometric.utils import scatter, softmax, k_hop_subgraph, get_laplacian, to_dense_adj
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader

from torch_cluster import radius_graph

import lightning.pytorch as pl

import e3nn
import e3nn.o3 as o3

from GotenNet import (
    get_split_sizes_from_lmax,
    MLP,
    Dense,
    Distance,
    ExpNormalSmearing,
    TensorInit,
    NodeInit,
    EdgeInit,
    GATA,
    EQFF,
    TensorLayerNorm,
    GatedVectorHead,
    CosineCutoff,
)

pl.seed_everything(42)
torch.set_float32_matmul_precision('high')


# In[2]:


class EMAB(nn.Module):
    def __init__(self, n_atom_basis, activation, n_heads, attn_dropout, lmax, linear_dropout):
        super(EMAB, self).__init__()

        self.n_heads=n_heads
        self.lmax=lmax
        self.attn_dropout=attn_dropout
        self.n_atom_basis=n_atom_basis
        self.d_head=n_atom_basis//n_heads

        InitDense = partial(Dense)
        self.q_proj_s=InitDense(self.n_atom_basis, self.d_head*self.n_heads, activation=None)
        self.k_proj_s=InitDense(self.n_atom_basis, self.d_head*self.n_heads, activation=None)
        self.v_proj_s=InitDense(self.n_atom_basis, self.d_head*self.n_heads, activation=None)

        self.q_proj_v=InitDense(self.n_atom_basis, self.d_head*self.n_heads, activation=None, bias=False)
        self.k_proj_v=nn.ModuleList(
            [
                InitDense(self.n_atom_basis, self.d_head*self.n_heads, activation=None, bias=False)
                for _i in range(self.lmax)
            ]
        )
        self.v_proj_v=nn.ModuleList(
            [
                InitDense(self.n_atom_basis, self.d_head*self.n_heads, activation=None, bias=False)
                for _i in range(self.lmax)
            ]
        )

        self.output_proj_s=InitDense(self.d_head*self.n_heads, self.n_atom_basis, activation=None)
        self.output_proj_v=InitDense(self.d_head*self.n_heads, self.n_atom_basis, activation=None, bias=False)

        self.reset_parameters()

    def reset_parameters(self):
        self.q_proj_s.reset_parameters()
        self.k_proj_s.reset_parameters()
        self.v_proj_s.reset_parameters()
        self.q_proj_v.reset_parameters()
        for l in self.k_proj_v:
            l.reset_parameters()
        for l in self.v_proj_v:
            l.reset_parameters()
        self.output_proj_s.reset_parameters()
        self.output_proj_v.reset_parameters()

    def forward(self, h_q, X_q, h_kv, X_kv, edge_index):
        row, col=edge_index
        
        N_q=h_q.shape[0]
        N_kv=h_kv.shape[0]

        q_s=self.q_proj_s(h_q).view(N_q, self.n_heads, self.d_head)
        k_s=self.k_proj_s(h_kv).view(N_kv, self.n_heads, self.d_head)
        v_s=self.v_proj_s(h_kv).view(N_kv, self.n_heads, self.d_head)

        if X_q is not None:
            X_q_proj=self.q_proj_v(X_q).view(N_q, (self.lmax+1)**2-1, self.n_heads, self.d_head)
        X_kv_split=torch.split(X_kv, get_split_sizes_from_lmax(self.lmax), dim=1)
        X_k_proj=torch.concat([w(X_kv_split[i]) for i, w in enumerate(self.k_proj_v)], dim=1).view(N_kv, (self.lmax+1)**2-1, self.n_heads, self.d_head)
        X_v_proj=torch.concat([w(X_kv_split[i]) for i, w in enumerate(self.v_proj_v)], dim=1).view(N_kv, (self.lmax+1)**2-1, self.n_heads, self.d_head)
        # X_v_proj=X_v_proj*v_s.unsqueeze(1)
        
        scalar_score=torch.sum(q_s[row]*k_s[col], dim=-1)
        if X_q is None:
            total_score=scalar_score/math.sqrt(self.d_head)
        else:
            steerable_score=torch.sum(X_q_proj[row]*X_k_proj[col], dim=(1, -1))
            total_score=(scalar_score+steerable_score)/math.sqrt(self.d_head*(self.lmax+1))
        attn_weights=softmax(total_score, row, dim=0)

        attn_weights=F.dropout(attn_weights, p=self.attn_dropout, training=self.training)

        out_s=scatter(v_s[col]*attn_weights.view(-1, self.n_heads, 1), row, dim=0)
        out_s=self.output_proj_s(out_s.view(N_q, 1, self.d_head*self.n_heads))

        out_v=scatter(X_v_proj[col]*attn_weights.view(-1, 1, self.n_heads, 1), row, dim=0)
        out_v=self.output_proj_v(out_v.view(N_q, (self.lmax+1)**2-1, self.d_head*self.n_heads))

        return out_s, out_v


# In[3]:


class IESAB(nn.Module):
    def __init__(self, n_atom_basis, activation, epsilon, num_heads, attn_dropout, lmax, n_inducing, linear_dropout):
        super(IESAB, self).__init__()
        
        self.n_inducing=n_inducing
        self.lmax=lmax

        self.inducing_h=nn.Parameter(torch.randn(n_inducing, 1, n_atom_basis))

        self.attn1=EMAB(n_atom_basis=n_atom_basis, n_heads=num_heads, lmax=lmax, attn_dropout=attn_dropout, activation=activation, linear_dropout=linear_dropout)
        self.attn2=EMAB(n_atom_basis=n_atom_basis, n_heads=num_heads, lmax=lmax, attn_dropout=attn_dropout, activation=activation, linear_dropout=linear_dropout)

        self.ffn1=EQFF(n_atom_basis=n_atom_basis, activation=activation, lmax=lmax, epsilon=epsilon, linear_dropout=linear_dropout)
        self.ffn2=EQFF(n_atom_basis=n_atom_basis, activation=activation, lmax=lmax, epsilon=epsilon, linear_dropout=linear_dropout)

        self.scalar_norm1=nn.LayerNorm(n_atom_basis)
        self.tensor_norm1=TensorLayerNorm(hidden_channels=n_atom_basis, trainable=True, lmax=lmax)

        self.scalar_norm2=nn.LayerNorm(n_atom_basis)
        self.tensor_norm2=TensorLayerNorm(hidden_channels=n_atom_basis, trainable=True, lmax=lmax)

        self.scalar_norm3=nn.LayerNorm(n_atom_basis)
        self.tensor_norm3=TensorLayerNorm(hidden_channels=n_atom_basis, trainable=True, lmax=lmax)

        self.reset_parameters()

    def reset_parameters(self):
        self.attn1.reset_parameters()
        self.attn2.reset_parameters()
        self.ffn1.reset_parameters()
        self.ffn2.reset_parameters()
        self.tensor_norm1.reset_parameters()
        self.tensor_norm2.reset_parameters()
        self.tensor_norm3.reset_parameters()

    def forward(self, h, X, batch):
        num_atoms=h.size(0)
        num_mols=batch.max()+1

        ex_inducing_h=self.inducing_h.repeat(num_mols, 1, 1)

        col=torch.arange(num_atoms, device=h.device).repeat_interleave(self.n_inducing)
        mol_indices=batch.repeat_interleave(self.n_inducing)
        inducing_local_indices=torch.arange(self.n_inducing, device=h.device).repeat(num_atoms)
        row=mol_indices*self.n_inducing+inducing_local_indices
        edge_index=torch.stack([row, col], dim=0)
        
        ex_dh_induced, ex_dX_induced=self.attn1(ex_inducing_h, None, h, X, edge_index)
        ex_h_induced=ex_inducing_h+ex_dh_induced
        ex_X_induced=ex_dX_induced

        ex_h_induced=self.scalar_norm1(ex_h_induced)
        ex_X_induced=self.tensor_norm1(ex_X_induced)
        
        ex_h_induced, ex_X_induced=self.ffn1(ex_h_induced, ex_X_induced)

        ex_h_induced=self.scalar_norm2(ex_h_induced)
        ex_X_induced=self.tensor_norm2(ex_X_induced)
        
        dh, dX=self.attn2(h, X, ex_h_induced, ex_X_induced, edge_index.flip(0))
        h=h+dh
        X=X+dX

        h=self.scalar_norm3(h)
        X=self.tensor_norm3(X)
        
        h, X=self.ffn2(h, X)
        
        return h, X


# In[4]:


class GlobalGotenNet(nn.Module):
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
        linear_dropout: float = 0.0,
        max_num_neighbors=32,
        n_global_interactions: int = 8,
        n_inducing=32,
    ):
        super(GlobalGotenNet, self).__init__()
        
        # Standard GotenNet components
        self.cutoff = cutoff
        self.n_atom_basis = n_atom_basis
        self.epsilon = epsilon
        self.distance = Distance(self.cutoff, max_num_neighbors=max_num_neighbors, loop=True)
        self.radial_basis = ExpNormalSmearing(cutoff=self.cutoff, n_rbf=n_rbf)
        self.sphere = TensorInit(l=lmax)
        self.A_na = nn.Embedding(max_z, n_atom_basis, padding_idx=0)
        self.node_init = NodeInit(hidden_channels=[self.n_atom_basis]*2, num_rbf=n_rbf, cutoff=self.cutoff, max_z=max_z)
        self.edge_init = EdgeInit(n_rbf, self.n_atom_basis)

        weight_init=nn.init.xavier_uniform_
        bias_init=nn.init.zeros_
        activation=F.silu
        
        # Standard GotenNet interaction blocks
        self.gata_list = nn.ModuleList(
            [
                GATA(
                    n_atom_basis=self.n_atom_basis,
                    activation=activation,
                    aggr=aggr,
                    weight_init=weight_init,
                    bias_init=bias_init,
                    cutoff=self.cutoff,
                    epsilon=self.epsilon,
                    num_heads=num_heads,
                    dropout=attn_dropout,
                    edge_updates=edge_updates,
                    last_layer=(i == n_interactions - 1),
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
                for i in range(n_interactions)
            ]
        )

        self.eqff_list = nn.ModuleList(
            [
                EQFF(
                    n_atom_basis=self.n_atom_basis,
                    activation=activation,
                    lmax=lmax,
                    epsilon=self.epsilon,
                    weight_init=weight_init,
                    bias_init=bias_init,
                    linear_dropout=linear_dropout
                )
                for i in range(n_interactions)
            ]
        )

        self.iesab_list = nn.ModuleList(
            [
                IESAB(
                    n_atom_basis=n_atom_basis, 
                    activation=activation, 
                    epsilon=epsilon, 
                    num_heads=num_heads,
                    attn_dropout=attn_dropout,
                    lmax=lmax,
                    n_inducing=n_inducing,
                    linear_dropout=linear_dropout,
                )
                for i in range(n_global_interactions)
            ]
        ) 
        self.scalar_norm = nn.ModuleList([nn.LayerNorm(self.n_atom_basis) for _ in range(n_interactions * 2)])
        self.tensor_norm = nn.ModuleList([TensorLayerNorm(hidden_channels=self.n_atom_basis, trainable=True, lmax=lmax) for _ in range(n_interactions * 2)])

        self.global_scalar_norm = nn.ModuleList([nn.LayerNorm(self.n_atom_basis) for _ in range(n_global_interactions)])
        self.global_tensor_norm = nn.ModuleList([TensorLayerNorm(hidden_channels=self.n_atom_basis, trainable=True, lmax=lmax) for _ in range(n_global_interactions)])

        self.vector_head=GatedVectorHead(n_atom_basis=n_atom_basis, activation=activation)

        InitMLP=partial(MLP, weight_init=weight_init, bias_init=bias_init)
        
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
        for l in self.iesab_list:
            l.reset_parameters()
        for l in self.global_tensor_norm:
            l.reset_parameters()
        self.vector_head.reset_parameters()

    def forward(self, inputs: Data) -> Tuple[Tensor, Tensor]:
        atomic_numbers, pos, batch = inputs.z, inputs.pos, inputs.batch
        edge_index, edge_diff, edge_vec = self.distance(pos, batch)

        h = self.A_na(atomic_numbers)
        phi_r0_ij = self.radial_basis(edge_diff)
        h = self.node_init(atomic_numbers, h, edge_index, edge_diff, phi_r0_ij)

        t_ij_init = self.edge_init(edge_index, phi_r0_ij, h)
        
        mask = edge_index[0] != edge_index[1]
        r0_ij = torch.norm(edge_vec[mask], dim=1).unsqueeze(1).clamp(min=self.epsilon)
        edge_vec[mask] = edge_vec[mask] / r0_ij
        rl_ij = self.sphere(edge_vec)
        
        equi_dim = ((self.sphere.l + 1) ** 2) - 1
        num_edges = scatter(torch.ones_like(edge_diff), edge_index[0], dim=0, reduce="sum")
        n_edges = num_edges[edge_index[0]]

        hs = h.shape
        X = torch.zeros((hs[0], equi_dim, hs[1]), device=h.device)
        h = h.unsqueeze(1)
        t_ij = t_ij_init

        for _i, (gata, eqff) in enumerate(zip(self.gata_list, self.eqff_list)):
            h = self.scalar_norm[_i * 2](h)
            X = self.tensor_norm[_i * 2](X)
            h, X, t_ij = gata(edge_index, h, X, rl_ij=rl_ij, t_ij=t_ij, r_ij=edge_diff, n_edges=n_edges)
            h = self.scalar_norm[_i * 2 + 1](h)
            X = self.tensor_norm[_i * 2 + 1](X)
            h, X = eqff(h, X)
            t_ij_max = torch.max(torch.abs(t_ij))
            t_ij = t_ij / t_ij_max.clamp(min=1e-8)

        for _i, iesab in enumerate(self.iesab_list):
            h = self.global_scalar_norm[_i](h)
            X = self.global_tensor_norm[_i](X)
            h, X = iesab(h, X, batch)

        h = h.squeeze(1)
        v_out=self.vector_head(h, X)
        
        return v_out


# In[5]:


'''
model=GlobalGotenNet(
    n_atom_basis=256,
    n_interactions=8,
    n_rbf=32,
    cutoff=5.0,
    max_z=100,
    num_heads=8,
    attn_dropout=0.1,
    edge_updates=True,
    lmax=3,
    aggr="add",
    scale_edge=False,
    sep_htr=True,
    sep_dir=True,
    sep_tensor=True,
    linear_dropout=0.0,
    max_num_neighbors=32,
    n_global_interactions=1,
    n_inducing=16,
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


# In[12]:


class GotenLightning(pl.LightningModule):
    def __init__(
        self,
        n_atom_basis=256,
        n_interactions=3,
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
        n_global_interactions=2,
        n_inducing=24,
        learning_rate: float=1e-4,
        warmup_epochs: int=0,
        max_epochs: int=1000,
    ):
        super().__init__()

        self.net=GlobalGotenNet(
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
            n_global_interactions=n_global_interactions,
            n_inducing=n_inducing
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

    def _calculate_value_loss(self, y_pred, y_true):
        return F.mse_loss(y_pred, y_true)
    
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

#    def on_before_optimizer_step(self, optimizer):
#        # Compute the 2-norm for each layer and log it
#        # If using mixed precision, gradients are already unscaled here
#        norms = grad_norm(self.net, norm_type=2)
#        self.log_dict(norms, prog_bar=True, on_step=True, on_epoch=False, logger=False, sync_dist=True)


# In[9]:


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


# In[13]:


train_set=HDF5Dataset("/global/scratch/users/gwu59/T1xData/aug_leftmost/NewtonNet/composition_splits/train0.h5")
val_set=HDF5Dataset("/global/scratch/users/gwu59/T1xData/aug_leftmost/NewtonNet/composition_splits/val0.h5")
test_set=HDF5Dataset("/global/scratch/users/gwu59/T1xData/aug_leftmost/NewtonNet/composition_splits/test.h5")

print("Successfully read datasets")

train_loader=DataLoader(train_set, batch_size=64, shuffle=True, num_workers=14, pin_memory=True)
val_loader=DataLoader(val_set, batch_size=128, shuffle=False, num_workers=14, pin_memory=True)
test_loader=DataLoader(test_set, batch_size=128, shuffle=False, num_workers=14, pin_memory=True)

print("Successfully load datasets")


# In[13]:


from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

val_losses = []

logger=CSVLogger("/global/scratch/users/gwu59/TrainLog/NewtonNet/attnout_logs", name="Goten0")
early_stopping=EarlyStopping(monitor="val_loss", mode="min", patience=25)
model_checkpoint=ModelCheckpoint(monitor="val_loss", mode="min", save_top_k=1, filename="Goten-{epoch}-{val_loss}")

model=GotenLightning()
trainer=pl.Trainer(
    default_root_dir="/global/scratch/users/gwu59/TrainLog/NewtonNet/attnout_logs/Goten0", 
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

