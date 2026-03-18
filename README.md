# LMHE-TSopt
This repository contains scripts of "Machine-Learned Leftmost Hessian Eigenvectors for Robust Transition State Finding" for training leftmost Hessian eigenvector (LMHE) predictors, running transition state (TS) optimizations and analyzing optimization results.

# Training
- `Train/GotenNet-GA`: Implementation and training scripts for GotenNet-GA models.
- `Train/GotenNet`: Implementation and training scripts for vanilla GotenNet models.

# Models
- `Models/GotenNet-GA`: Model checkpoints, hyper-parameters and training metrics logs for GotenNet-GA models.
  -  `attnout1_logs`: Small scale model.
  -  `attnout3_logs`: Medium scale model, with `version_0` being an intermediate checkpoint and `version_0-1` being the final model.
  -  `production_logs`: Ensemble of medium scale models, with `version_n` (n=0~4) being intermediate checkpoints and `version_n-1` being the final models.
- `Models/GotenNet`: Model checkpoints, hyper-parameters and training logs for vanilla GotenNet models.
  -  `vanilla_logs`: Small scale model.
  -  `vanilla1_logs`: Medium scale model.

# TS Optimization
- `TSopt/qn`: TS optimization script for the quasi-Newton (TS-BFGS) method.
- `TSopt/full`: TS optimization script for the full Hessian method.
- `TSopt/ts-attnout3-version0-1`: TS optimization scripts for the single inference LMHE method.
- `TSopt/ensemble5-ts-attnout3-version0-1`: TS optimization scripts for the ensemble LMHE method.

# Analysis
- `Analysis/AnalyzeUncertain.ipynb`: Notebook for analyze ensemble consistency.
- `Analysis/AnalyzeTS.ipynb`: Notebook for analyze TS optimization results.

# Acknowledgements
LMHE optimizer is built on the innovative foundations provided by the projects below.
- [NewtonNet](https://github.com/THGLab/NewtonNet/tree/HessianCalculator)
- [MLHessian-TSopt](https://github.com/THGLab/MLHessian-TSopt)
- [e3nn](https://github.com/e3nn/e3nn)
- [GotenNet](https://github.com/sarpaykent/GotenNet/tree/main)
- [Sella](https://github.com/zadorlab/sella)

# Note
For detailed information on setup and configuration, please feel free to reach out to corresponding paper authors (including me) for assistance.
