from skfda.representation.basis import BSplineBasis
from scipy.special import legendre
import numpy as np
import torch

from typing import Optional


def get_basis(basis_name:str, n_basis:int, data_shape:int, device:Optional[str]='cuda'):
    assert basis_name in ['fourier', 'legendre', 'bspline']
    if basis_name == 'fourier':
        support = np.linspace(0, 1, data_shape)
        factor = np.sqrt(2.0)
        basis = [factor * np.sin(np.pi * (i + 1) * support) if i % 2 == 1
                 else factor * np.cos(np.pi * i * support) if i > 0
                 else np.ones_like(support)
                 for i in range(n_basis)]
    elif basis_name == 'legendre':
        support = np.linspace(-1, 1, data_shape)
        basis = [legendre(i)(support) for i in range(n_basis)]
    elif basis_name == 'bspline':
        support = np.linspace(0, 1, data_shape)
        basis = BSplineBasis(domain_range=(0, 1), n_basis=n_basis)
        basis = basis(support).squeeze(-1)
    basis = np.array(basis)
    basis = torch.from_numpy(basis).to(torch.float32).to(device)
    return basis
