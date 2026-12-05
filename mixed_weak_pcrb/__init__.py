"""Fixed-quadrature mixed local weak-form PCRB-Net used in Chapter 4.

The package contains four physical-field branches and the three numerical
verification problems released for academic review. Reference solutions are
used during post-training evaluation only, not as supervised training labels.
"""

from .problem import LocalGaussianPlate, NavierPlate, build_problem

__all__ = ["NavierPlate", "LocalGaussianPlate", "build_problem"]
