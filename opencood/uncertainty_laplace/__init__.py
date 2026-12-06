"""
Diagonal Laplace approximation for the detectors.

diagonal_laplace.py    the DiagonalLaplace class (curvature, prior, predictive)
compute_laplace.py     step 1: fit the curvature on the OPV2V training set
inference_laplace.py   step 2: test with Laplace uncertainty
"""
from .diagonal_laplace import DiagonalLaplace
