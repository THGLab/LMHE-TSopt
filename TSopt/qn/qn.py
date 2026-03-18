import os
import json
import warnings
from time import localtime, strftime
from typing import Union, Callable, Optional
from tqdm.notebook import tqdm

import numpy as np

from ase import Atoms
from ase.optimize.optimize import Optimizer
from ase.utils import basestring
from ase.visualize import view
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io.trajectory import Trajectory
from ase.io import read, write
from ase import units

from sella import IRC, Sella

import scipy
from scipy.linalg import eigh
from scipy.integrate import LSODA

from newtonnet.utils.ase_interface import MLAseCalculator


# In[2]:

mlcalculator = MLAseCalculator(
    model_path='/global/scratch/users/gwu59/MLHessian-TSopt/Models/FinetunedModels/training_56/models/best_model_state.tar',
    settings_path='/global/scratch/users/gwu59/MLHessian-TSopt/Models/FinetunedModels/training_56/run_scripts/config0.yml',
    hess_method=None,
    disagreement='values',
    device='cuda',
)

noise_list=['00', '01', '02', '05', '06', '07', '08', '09', '10', '11', '12', '13', '14', '15']


# In[10]:

for s_idx in range(0, 10):
    if not os.path.exists(f"/global/scratch/users/gwu59/opt-tests/outputs/qn/set{s_idx}"):
        os.mkdir(f"/global/scratch/users/gwu59/opt-tests/outputs/qn/set{s_idx}")
    for noise in noise_list:
        if not os.path.exists(f"/global/scratch/users/gwu59/opt-tests/outputs/qn/set{s_idx}/noise{noise}"):
            os.mkdir(f"/global/scratch/users/gwu59/opt-tests/outputs/qn/set{s_idx}/noise{noise}")
        for rxn in range(265):
            try:
                mol=read(f"/global/scratch/users/gwu59/opt-tests/ts-guess/set{s_idx}/noise{noise}/{rxn:03}noise{noise}.xyz")
                mol.calc=mlcalculator
                
                dyn=Sella(
                    mol,
                    eig=True,
                    order=1,
                    logfile=f"/global/scratch/users/gwu59/opt-tests/outputs/qn/set{s_idx}/noise{noise}/{rxn:03}noise{noise}.log",
                    trajectory=f"/global/scratch/users/gwu59/opt-tests/outputs/qn/set{s_idx}/noise{noise}/{rxn:03}noise{noise}.traj",
                )
                
                dyn.run(0.01, 1000)
                
                write(f"/global/scratch/users/gwu59/opt-tests/outputs/qn/set{s_idx}/noise{noise}/{rxn:03}noise{noise}_TS_optimized.xyz", mol)
                
                mol=read(f"/global/scratch/users/gwu59/opt-tests/outputs/qn/set{s_idx}/noise{noise}/{rxn:03}noise{noise}_TS_optimized.xyz")
                mol.calc=mlcalculator
                # n_atoms=len(mol)
                
                # mlcalculator.calculate(mol)
                # print(scipy.linalg.eigvalsh(mlcalculator.results["hessian"].reshape(3*n_atoms, 3*n_atoms)))
                
                opt = IRC(mol, logfile=None, trajectory=None, dx=0.1, eta=1e-4, gamma=0.4, keep_going=True)
                opt.run(fmax=0.01, steps=1000, direction='forward')
                write(f"/global/scratch/users/gwu59/opt-tests/outputs/qn/set{s_idx}/noise{noise}/{rxn:03}noise{noise}_R_irc.xyz", mol)
                opt.run(fmax=0.01, steps=1000, direction='reverse')
                write(f"/global/scratch/users/gwu59/opt-tests/outputs/qn/set{s_idx}/noise{noise}/{rxn:03}noise{noise}_P_irc.xyz", mol)
            except:
                print(rxn)
                continue
