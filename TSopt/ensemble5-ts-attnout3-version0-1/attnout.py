#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import warnings
from time import localtime, strftime
from typing import Union, Callable, Optional

import numpy as np

from ase import Atoms
from ase.optimize.optimize import Optimizer
from ase.utils import basestring
from ase.io.trajectory import Trajectory
from ase.io import read, write

from sella import IRC
from sella.optimize.restricted_step import get_restricted_step
from sella.utilities.math import modified_gram_schmidt
from sella.linalg import ApproximateHessian
from sella.internal import Internals, Constraints, DuplicateInternalError

import scipy
from scipy.linalg import eigh

import torch
import torch.nn.functional as F
from torch.func import stack_module_state, functional_call, vmap

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from GotenAttnOut import GlobalGotenNet

from newtonnet.utils.ase_interface import MLAseCalculator

from tqdm import tqdm


# In[2]:


_default_kwargs = dict(
    saddle=dict(
        delta0=0.1,
        sigma_inc=1.15,
        sigma_dec=0.65,
        rho_inc=1.035,
        rho_dec=5.0,
        method='prfo',
        eig=True,
    )
)


# In[3]:


class calc_leftmost_ensemble:
    def __init__(self, model_paths, device=None):
        if not device:
            device=torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        self.device=device

        self.num_nets=len(model_paths)
        models=[]

        for model_path in model_paths:
        
            checkpoint=torch.load(model_path, map_location='cpu')
            hyper_parameters=checkpoint["hyper_parameters"]
            
            hyper_parameters.pop("learning_rate")
            hyper_parameters.pop("warmup_epochs")
            hyper_parameters.pop("max_epochs")
            
            net=GlobalGotenNet(**hyper_parameters)
            
            model_weights=checkpoint["state_dict"]
            
            for key in list(model_weights):
                model_weights[key.replace("net.", "", 1)]=model_weights.pop(key)
            
            net.load_state_dict(model_weights)
            net.to(device)
            net.eval()

            models.append(net)

        self.params, self.buffers=stack_module_state(models)
        
        def wrapper(params, buffers, data):
            return functional_call(models[0], (params, buffers), (data,))

        self.vmap_model=vmap(wrapper, in_dims=(0, 0, None))

    def calc_uncertainty(self, predictions):
        outer_products=torch.einsum('ni,nj->nij', predictions, predictions)
        Q_tensor=torch.mean(outer_products, dim=0)
        L=torch.linalg.eigvalsh(Q_tensor)
        lambda_max=L[-1]
        uncertainty=1.0-lambda_max
        return uncertainty.item()
        
    def calculate(self, atoms):
        natoms=len(atoms)
        
        z=atoms.get_atomic_numbers()
        pos=atoms.get_positions()
        
        z=torch.tensor(z, dtype=torch.int, device=self.device)
        pos=torch.tensor(pos, dtype=torch.float32, device=self.device)

        data=Data(z=z, pos=pos)
        data.batch=torch.zeros(natoms, dtype=torch.long, device=self.device)

        leftmosts=[]
        
        with torch.no_grad():
            predictions=self.vmap_model(self.params, self.buffers, data).view(self.num_nets, natoms*3)
            predictions=F.normalize(predictions, p=2, dim=1)
            
            uncertainty=self.calc_uncertainty(predictions)
            
            mean_prediction=torch.mean(predictions, dim=0)
            mean_prediction=F.normalize(mean_prediction, p=2, dim=0)
            
        return mean_prediction.cpu().numpy(), uncertainty


# In[4]:


class NewtonHess:
    def __init__(self, model_path, settings_path, device='cuda'):
        self.net=mlcalculator = MLAseCalculator(
            model_path=model_path,
            settings_path=settings_path,
            hess_method='autograd',
            disagreement='values',
            device=device,
        )

    def calculate(self, atoms):
        n_atoms=len(atoms)
        dim=n_atoms*3
        
        self.net.calculate(atoms)
        return self.net.results["hessian"].reshape(dim, dim)


# In[5]:


class PTSBFGS:
    def __init__(
        self,
        leftmost_function,
        full_function,
        threshold=0.065,
        r_prev=None,
        f_prev=None,
    ):
        self.leftmost_function=leftmost_function
        self.full_function=full_function
        self.threshold=threshold
        self.H=None
        self.r_prev=r_prev
        self.f_prev=f_prev

    def initialize(self, atoms, dim, v1):
        P1=np.outer(v1, v1)
        
        I=np.eye(dim)
        perp=I-P1
        
        self.H=(-1)*P1+perp
        self.lam1=-1
        
        self.r_prev=atoms.get_positions().flatten()
        self.f_prev=atoms.get_forces().flatten()

    def calc_full(self, atoms, dim):
        self.H=self.full_function(atoms).reshape(dim, dim)
        self.lam1=scipy.linalg.eigvalsh(self.H, subset_by_index=[0, 0]).item()
        self.r_prev=atoms.get_positions().flatten()
        self.f_prev=atoms.get_forces().flatten()

    def calc_H(self, atoms, initialize, full):
        n_atoms=len(atoms)
        dim=n_atoms*3

        if full:
            self.calc_full(atoms, dim)
            return True, self.H

        r=atoms.get_positions().flatten()
        f=atoms.get_forces().flatten()
        v1, uncertainty=self.leftmost_function(atoms)
        # v1=v1/scipy.linalg.norm(v1)

        if uncertainty>=self.threshold:
            return False, None
        
        if initialize:
            self.initialize(atoms, dim, v1)
            return True, self.H

        s_k=r-self.r_prev
        y_k=self.f_prev-f

        self.r_prev=r.copy()
        self.f_prev=f.copy()

        P1=np.outer(v1, v1)

        I=np.eye(dim)
        P_perp=I-P1

        s_perp=P_perp@s_k
        y_perp=P_perp@y_k
        H_perp=P_perp@self.H@P_perp

        lams, vecs=scipy.linalg.eigh(H_perp)
        absB = vecs @ (np.abs(lams[:, np.newaxis]) * (vecs.T))
        absBs = absB @ s_perp
        M=np.outer(y_perp, y_perp)+np.outer(absBs, absBs)

        j=y_perp-H_perp @ s_perp
        Ms=M@s_perp
        u_denom=np.dot(s_perp, Ms)
        if abs(u_denom) > 1e-9:
            u=Ms/u_denom
            E=np.outer(u, j)+np.outer(j, u)-np.outer(u, np.dot(j, s_perp)*u)
            H_perp_k_1=H_perp+E
        else:
            H_perp_k_1=H_perp
        
        lam1_perp=scipy.linalg.eigvalsh(H_perp_k_1, subset_by_index=[0, 0]).item()

        v1_s=np.dot(v1, s_k)
        v1_y=np.dot(v1, y_k)
        if v1_s<0:
            v1_s=-v1_s
            v1_y=-v1_y

        if v1_s>1e-9:
            lambda_1_approx=v1_y/v1_s
        else:
            lambda_1_approx=self.lam1

        if lambda_1_approx > lam1_perp:
            lambda_1_approx=lam1_perp-1
        if lambda_1_approx >= 0:
            lambda_1_approx=-1

        # print(lambda_1_approx)

        H_parallel=lambda_1_approx*P1
        
        self.H=H_parallel+H_perp_k_1
        self.lam1=lambda_1_approx
        
        return True, self.H


# In[6]:


class PES:
    def __init__(
        self,
        atoms: Atoms,
        H0: np.ndarray = None,
        constraints: Constraints = None,
        eigensolver: str = 'jd0',
        trajectory: Union[str, Trajectory] = None,
        eta: float = 1e-4,
        v0: np.ndarray = None,
        proj_trans: bool = None,
        proj_rot: bool = None,
        hessian_function: Callable = None,
    ) -> None:
        self.atoms = atoms
        if constraints is None:
            constraints = Constraints(self.atoms)
        if proj_trans is None:
            if constraints.internals['translations']:
                proj_trans = False
            else:
                proj_trans = True
        if proj_trans:
            try:
                constraints.fix_translation()
            except DuplicateInternalError:
                pass

        if proj_rot is None:
            if np.any(atoms.pbc):
                proj_rot = False
            else:
                proj_rot = True
        if proj_rot:
            try:
                constraints.fix_rotation()
            except DuplicateInternalError:
                pass
        self.cons = constraints
        self.eigensolver = eigensolver

        if trajectory is not None:
            if isinstance(trajectory, basestring):
                self.traj = Trajectory(trajectory, 'w', self.atoms)
            else:
                self.traj = trajectory
        else:
            self.traj = None

        self.eta = eta
        self.v0 = v0

        self.neval = 0
        self.curr = dict(
            x=None,
            f=None,
            g=None,
        )
        self.last = self.curr.copy()

        # Internal coordinate specific things
        self.int = None
        self.dummies = None

        self.dim = 3 * len(atoms)
        self.ncart = self.dim
        if H0 is None:
            self.set_H(None, initialized=False)
        else:
            self.set_H(H0, initialized=True)

        self.savepoint = dict(apos=None, dpos=None)
        self.first_diag = True

        self.hessian_function = hessian_function

    apos = property(lambda self: self.atoms.positions.copy())
    dpos = property(lambda self: None)

    def save(self):
        self.savepoint = dict(apos=self.apos, dpos=self.dpos)

    def restore(self):
        apos = self.savepoint['apos']
        dpos = self.savepoint['dpos']
        assert apos is not None
        self.atoms.positions = apos
        if dpos is not None:
            self.dummies.positions = dpos

    # Position getter/setter
    def set_x(self, target):
        diff = target - self.get_x()
        self.atoms.positions = target.reshape((-1, 3))
        return diff, diff, self.curr.get('g', np.zeros_like(diff))

    def get_x(self):
        return self.apos.ravel().copy()

    # Hessian getter/setter
    def get_H(self):
        return self.H

    def set_H(self, target, *args, **kwargs):
        self.H = ApproximateHessian(
            self.dim, self.ncart, target, *args, **kwargs
        )

    # Hessian of the constraints
    def get_Hc(self):
        return self.cons.hessian().ldot(self.curr['L'])

    # Hessian of the Lagrangian
    def get_HL(self):
        return self.get_H() - self.get_Hc()

    # Getters for constraints and their derivatives
    def get_res(self):
        return self.cons.residual()

    def get_drdx(self):
        return self.cons.jacobian()

    def _calc_basis(self):
        drdx = self.get_drdx()
        U, S, VT = np.linalg.svd(drdx)
        ncons = np.sum(S > 1e-6)
        Ucons = VT[:ncons].T
        Ufree = VT[ncons:].T
        Unred = np.eye(self.dim)
        return drdx, Ucons, Unred, Ufree

    def write_traj(self):
        if self.traj is not None:
            self.traj.write()

    def eval(self):
        self.neval += 1
        f = self.atoms.get_potential_energy()
        g = -self.atoms.get_forces().ravel()
        self.write_traj()
        return f, g

    def _calc_eg(self, x):
        self.save()
        self.set_x(x)

        f, g = self.eval()

        self.restore()
        return f, g

    def get_scons(self):
        """Returns displacement vector for linear constraint correction."""
        Ucons = self.get_Ucons()

        scons = -Ucons @ np.linalg.lstsq(
            self.get_drdx() @ Ucons,
            self.get_res(),
            rcond=None,
        )[0]
        return scons

    def _update(self, feval=True):
        x = self.get_x()
        new_point = True
        if self.curr['x'] is not None and np.all(x == self.curr['x']):
            if feval and self.curr['f'] is None:
                new_point = False
            else:
                return False
        drdx, Ucons, Unred, Ufree = self._calc_basis()

        if feval:
            f, g = self.eval()
        else:
            f = None
            g = None

        if new_point:
            self.last = self.curr.copy()

        self.curr['x'] = x
        self.curr['f'] = f
        self.curr['g'] = g
        self._update_basis()
        return True

    def _update_basis(self):
        drdx, Ucons, Unred, Ufree = self._calc_basis()
        self.curr['drdx'] = drdx
        self.curr['Ucons'] = Ucons
        self.curr['Unred'] = Unred
        self.curr['Ufree'] = Ufree

        if self.curr['g'] is None:
            L = None
        else:
            L = np.linalg.lstsq(drdx.T, self.curr['g'], rcond=None)[0]
        self.curr['L'] = L

    def _update_H(self, dx, dg):
        if self.last['x'] is None or self.last['g'] is None:
            return
        self.H.update(dx, dg)

    def get_f(self):
        self._update()
        return self.curr['f']

    def get_g(self):
        self._update()
        return self.curr['g'].copy()

    def get_Unred(self):
        self._update(False)
        return self.curr['Unred']

    def get_Ufree(self):
        self._update(False)
        return self.curr['Ufree']

    def get_Ucons(self):
        self._update(False)
        return self.curr['Ucons']

    # FIXME: temporary functions for backwards compatibility
    def get_projected_forces(self):
        """Returns Nx3 array of atomic forces orthogonal to constraints."""
        g = self.get_g()
        Ufree = self.get_Ufree()
        return -((Ufree @ Ufree.T) @ g).reshape((-1, 3))

    def converged(self, fmax, cmax=1e-5):
        fmax1 = np.linalg.norm(self.get_projected_forces(), axis=1).max()
        cmax1 = np.linalg.norm(self.get_res())
        conv = (fmax1 < fmax) and (cmax1 < cmax)
        return conv, fmax1, cmax1

    def wrap_dx(self, dx):
        return dx

    def get_df_pred(self, dx, g, H):
        if H is None:
            return None
        return g.T @ dx + (dx.T @ H @ dx) / 2.

    def kick(self, dx, diag=False, **diag_kwargs):
        x0 = self.get_x()
        f0 = self.get_f()
        g0 = self.get_g()
        B0 = self.H.asarray()

        dx_initial, dx_final, g_par = self.set_x(x0 + dx)

        df_pred = self.get_df_pred(dx_initial, g0, B0)
        dg_actual = self.get_g() - g_par
        df_actual = self.get_f() - f0
        if df_pred is None:
            ratio = None
        else:
            ratio = df_actual / df_pred

        self._update_H(dx_final, dg_actual)

        if diag:
            self.calculate_hessian(initialize=False)

        return ratio

    def calculate_hessian(self, initialize=False):
        assert self.hessian_function is not None
        flag, new_B=self.hessian_function(self.atoms, initialize, full=False)
        if not flag:
            flag, new_B=self.hessian_function(self.atoms, initialize, full=True)
        self.H.set_B(new_B)


# In[7]:


class Sella(Optimizer):
    def __init__(
        self,
        atoms: Atoms,
        restart: bool = None,
        logfile: str = '-',
        trajectory: Union[str, Trajectory] = None,
        master: bool = None,
        delta0: float = None,
        sigma_inc: float = None,
        sigma_dec: float = None,
        rho_dec: float = None,
        rho_inc: float = None,
        order: int = 1,
        eig: bool = None,
        eta: float = 1e-4,
        method: str = None,
        gamma: float = 0.1,
        threepoint: bool = False,
        constraints: Constraints = None,
        constraints_tol: float = 1e-5,
        v0: np.ndarray = None,
        append_trajectory: bool = False,
        rs: str = None,
        nsteps_per_diag: int = 3,
        diag_every_n: Optional[int] = None,
        hessian_function = None,
        **kwargs
    ):
        default = _default_kwargs['saddle']

        if trajectory is not None:
            if isinstance(trajectory, basestring):
                mode = "a" if append_trajectory else "w"
                trajectory = Trajectory(trajectory, mode=mode,
                                        atoms=atoms, master=master)

        asetraj = None
        self.peskwargs = kwargs.copy()
        self.initialize_pes(
            atoms,
            trajectory,
            order,
            eta,
            constraints,
            v0,
            hessian_function,
            **kwargs
        )

        if rs is None:
            rs = 'ras'
        self.rs = get_restricted_step(rs)
        Optimizer.__init__(self, atoms, restart=restart,
                           logfile=logfile, trajectory=asetraj,
                           master=master)

        if delta0 is None:
            delta0 = default['delta0']
        if rs in ['mis', 'ras']:
            self.delta = delta0
        else:
            self.delta = delta0 * self.pes.get_Ufree().shape[1]

        if sigma_inc is None:
            self.sigma_inc = default['sigma_inc']
        else:
            self.sigma_inc = sigma_inc

        if sigma_dec is None:
            self.sigma_dec = default['sigma_dec']
        else:
            self.sigma_dec = sigma_dec

        if rho_inc is None:
            self.rho_inc = default['rho_inc']
        else:
            self.rho_inc = rho_inc

        if rho_dec is None:
            self.rho_dec = default['rho_dec']
        else:
            self.rho_dec = rho_dec

        if method is None:
            self.method = default['method']
        else:
            self.method = method

        if eig is None:
            self.eig = default['eig']
        else:
            self.eig = eig

        self.ord = order
        self.eta = eta
        self.delta_min = self.eta
        self.constraints_tol = constraints_tol
        self.diagkwargs = dict(gamma=gamma, threepoint=threepoint)
        self.rho = 1.

        if self.ord != 0 and not self.eig:
            warnings.warn("Saddle point optimizations with eig=False will "
                          "most likely fail!\n Proceeding anyway, but you "
                          "shouldn't be optimistic.")

        self.initialized = False
        self.xi = 1.
        self.nsteps_per_diag = nsteps_per_diag
        self.nsteps_since_diag = 0
        self.diag_every_n = np.inf if diag_every_n is None else diag_every_n

    def initialize_pes(
        self,
        atoms: Atoms,
        trajectory: str = None,
        order: int = 1,
        eta: float = 1e-4,
        constraints: Constraints = None,
        v0: np.ndarray = None,
        hessian_function: Optional[Callable[[Atoms], np.ndarray]] = None,
        **kwargs
    ):
        if constraints is None:
            constraints = Constraints(atoms)
        self.constraints = constraints
        self.pes = PES(
            atoms,
            constraints=constraints,
            trajectory=trajectory,
            eta=eta,
            v0=v0,
            hessian_function=hessian_function,
            **kwargs
        )
        self.trajectory = self.pes.traj

    def _predict_step(self):
        if not self.initialized:
            self.pes.get_g()
            if self.eig:
                self.pes.calculate_hessian(initialize=True)
                self.nsteps_since_diag = -1
            self.initialized = True

        self.pes.cons.disable_satisfied_inequalities()
        self.pes._update_basis()
        self.pes.save()
        all_valid = False
        x0 = self.pes.get_x()
        while not all_valid:
            s, smag = self.rs(
                self.pes, self.ord, self.delta, method=self.method
            ).get_s()
            self.pes.set_x(x0 + s)
            all_valid = self.pes.cons.validate_inequalities()
            self.pes._update_basis()
            self.pes.restore()
        self.pes._update_basis()
        return s, smag

    def step(self):
        s, smag = self._predict_step()

        # Determine if we need to call the eigensolver, then step
        if self.nsteps_since_diag >= self.diag_every_n:
            ev = True
        elif self.eig and self.nsteps_since_diag >= self.nsteps_per_diag:
            if self.pes.H.evals is None:
                ev = True
            else:
                Unred = self.pes.get_Unred()
                ev = (self.pes.get_HL().project(Unred)
                                       .evals[:self.ord] > 0).any()
        else:
            ev = False

        if ev:
            self.nsteps_since_diag = 0
        else:
            self.nsteps_since_diag += 1

        rho = self.pes.kick(s, ev, **self.diagkwargs)

        # Update trust radius
        if rho is None:
            pass
        elif rho < 1./self.rho_dec or rho > self.rho_dec:
            self.delta = max(smag * self.sigma_dec, self.delta_min)
        elif 1./self.rho_inc < rho < self.rho_inc:
            self.delta = max(self.sigma_inc * smag, self.delta)
        self.rho = rho
        if self.rho is None:
            self.rho = 1.

    def converged(self, forces=None):
        return self.pes.converged(self.fmax)[0]

    def log(self, forces=None):
        if self.logfile is None:
            return
        _, fmax, cmax = self.pes.converged(self.fmax)
        e = self.pes.get_f()
        T = strftime("%H:%M:%S", localtime())
        name = self.__class__.__name__
        buf = " " * len(name)
        if self.nsteps == 0:
            self.logfile.write(buf + "{:>4s} {:>8s} {:>15s} {:>12s} {:>12s} "
                               "{:>12s} {:>12s}\n"
                               .format("Step", "Time", "Energy", "fmax",
                                       "cmax", "rtrust", "rho"))
        self.logfile.write("{} {:>3d} {:>8s} {:>15.6f} {:>12.4f} {:>12.4f} "
                           "{:>12.4f} {:>12.4f}\n"
                           .format(name, self.nsteps, T, e, fmax, cmax,
                                   self.delta, self.rho))
        self.logfile.flush()


# In[8]:


mlcalculator = MLAseCalculator(
    model_path='/global/scratch/users/gwu59/MLHessian-TSopt/Models/FinetunedModels/training_56/models/best_model_state.tar',
    settings_path='/global/scratch/users/gwu59/MLHessian-TSopt/Models/FinetunedModels/training_56/run_scripts/config0.yml',
    hess_method=None,
    disagreement='values',
    device='cuda',
)

model_paths=[
    "/global/scratch/users/gwu59/TrainLog/NewtonNet/production_logs/Goten0/version_0-1/checkpoints/Goten-epoch=214-val_loss=0.21758417785167694.ckpt",
    "/global/scratch/users/gwu59/TrainLog/NewtonNet/production_logs/Goten0/version_1-1/checkpoints/Goten-epoch=241-val_loss=0.212224543094635.ckpt",
    "/global/scratch/users/gwu59/TrainLog/NewtonNet/production_logs/Goten0/version_2-1/checkpoints/Goten-epoch=157-val_loss=0.21397753059864044.ckpt",
    "/global/scratch/users/gwu59/TrainLog/NewtonNet/production_logs/Goten0/version_3-1/checkpoints/Goten-epoch=166-val_loss=0.2169029712677002.ckpt",
    "/global/scratch/users/gwu59/TrainLog/NewtonNet/production_logs/Goten0/version_4-1/checkpoints/Goten-epoch=218-val_loss=0.22185279428958893.ckpt",
]

leftmost_ensemble=calc_leftmost_ensemble(model_paths=model_paths)

full=NewtonHess(
    model_path='/global/scratch/users/gwu59/MLHessian-TSopt/Models/FinetunedModels/training_56/models/best_model_state.tar',
    settings_path='/global/scratch/users/gwu59/MLHessian-TSopt/Models/FinetunedModels/training_56/run_scripts/config0.yml',
)

noise_list=['00', '01', '02', '05', '06', '07', '08', '09', '10', '11', '12', '13', '14', '15']


# In[11]:

tau_name='030'
tau=0.030

for s_idx in range(0, 10):
    if not os.path.exists(f"/global/scratch/users/gwu59/opt-tests/outputs/ensemble5-{tau_name}-ts-attnout3-version0-1/set{s_idx}"):
        os.mkdir(f"/global/scratch/users/gwu59/opt-tests/outputs/ensemble5-{tau_name}-ts-attnout3-version0-1/set{s_idx}")
    for noise in noise_list:
        if not os.path.exists(f"/global/scratch/users/gwu59/opt-tests/outputs/ensemble5-{tau_name}-ts-attnout3-version0-1/set{s_idx}/noise{noise}"):
            os.mkdir(f"/global/scratch/users/gwu59/opt-tests/outputs/ensemble5-{tau_name}-ts-attnout3-version0-1/set{s_idx}/noise{noise}")
        for rxn in range(265):
            try:
                mol=read(f"/global/scratch/users/gwu59/opt-tests/ts-guess/set{s_idx}/noise{noise}/{rxn:03}noise{noise}.xyz")
                mol.calc=mlcalculator
                
                approxH=PTSBFGS(leftmost_function=leftmost_ensemble.calculate, full_function=full.calculate, threshold=tau)
                
                dyn=Sella(
                    mol,
                    eig=True,
                    diag_every_n=0,
                    hessian_function=approxH.calc_H,
                    logfile=f"/global/scratch/users/gwu59/opt-tests/outputs/ensemble5-{tau_name}-ts-attnout3-version0-1/set{s_idx}/noise{noise}/{rxn:03}noise{noise}.log",
                    trajectory=f"/global/scratch/users/gwu59/opt-tests/outputs/ensemble5-{tau_name}-ts-attnout3-version0-1/set{s_idx}/noise{noise}/{rxn:03}noise{noise}.traj",
                )
                
                dyn.run(0.01, 1000)
                
                write(f"/global/scratch/users/gwu59/opt-tests/outputs/ensemble5-{tau_name}-ts-attnout3-version0-1/set{s_idx}/noise{noise}/{rxn:03}noise{noise}_TS_optimized.xyz", mol)
                
                mol=read(f"/global/scratch/users/gwu59/opt-tests/outputs/ensemble5-{tau_name}-ts-attnout3-version0-1/set{s_idx}/noise{noise}/{rxn:03}noise{noise}_TS_optimized.xyz")
                mol.calc=mlcalculator
                # n_atoms=len(mol)
                
                # mlcalculator.calculate(mol)
                # print(scipy.linalg.eigvalsh(mlcalculator.results["hessian"].reshape(3*n_atoms, 3*n_atoms)))
                
                opt = IRC(mol, logfile=None, trajectory=None, dx=0.1, eta=1e-4, gamma=0.4, keep_going=True)
                opt.run(fmax=0.01, steps=1000, direction='forward')
                write(f"/global/scratch/users/gwu59/opt-tests/outputs/ensemble5-{tau_name}-ts-attnout3-version0-1/set{s_idx}/noise{noise}/{rxn:03}noise{noise}_R_irc.xyz", mol)
                opt.run(fmax=0.01, steps=1000, direction='reverse')
                write(f"/global/scratch/users/gwu59/opt-tests/outputs/ensemble5-{tau_name}-ts-attnout3-version0-1/set{s_idx}/noise{noise}/{rxn:03}noise{noise}_P_irc.xyz", mol)
            except:
                print(rxn)
                continue
