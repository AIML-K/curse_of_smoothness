import torch
from torch import nn

from typing import Callable, Optional

from src.basis import get_basis


class FuntionalDenseLayer(nn.Module):
    def __init__(
            self,
            basis: tuple[str, int],
            in_dim: int,
            out_dim: int,
            data_shape: int,
            activation: Callable,
            pooling: bool,
            residual: bool,
            mode: str,
            device: Optional[str] = 'cuda'
            ):
        super().__init__()
        assert mode in ['R', 'H']

        if mode == 'H':
            weight = torch.zeros((in_dim, out_dim, basis[1])).to(device)
        else:
            weight = torch.zeros((in_dim, out_dim, 2, basis[1])).to(device)
        bias = torch.zeros((out_dim, basis[1])).to(device)
        nn.init.kaiming_uniform_(weight)
        nn.init.kaiming_uniform_(bias)
        self.weight = nn.Parameter(weight, requires_grad=True)
        self.bias = nn.Parameter(bias, requires_grad=True)
        self.basis = get_basis(basis_name=basis[0], 
                               n_basis=basis[1], 
                               data_shape=data_shape, 
                               device=device)
        self.activation = activation
        self.pooling = pooling
        self.residual = residual
        self.mode = mode
        self.device = device
        
    def forward(self, x):
        weight_function = self.weight @ self.basis
        bias_function = self.bias @ self.basis
        if self.mode == 'H':
            h = torch.einsum('cht,bct->bht', weight_function, x)
        else:
            h = torch.einsum('cht,bct->bct', weight_function[:, :, 0, :], x) / self.weight.shape[1]
            h = torch.einsum('cht,bct->bht', weight_function[:, :, 1, :], h)
        h += bias_function
        if self.pooling:
            h = h.mean(dim=-1)
        h = self.activation(h)
        if self.residual:
            factor = h.shape[1] // x.shape[1] + 1
            h = h + x.repeat(1, factor, 1)[:, :h.shape[1], :]
        return h


class FunctionalNeuralNetwork(nn.Module):
    def __init__(
            self,
            layer_dict: dict,
            data_shape: tuple[int, int],
            dim_hidden: Optional[int],
            num_class: Optional[int],
            device: Optional[str] = 'cuda'
            ):
        super().__init__()
        self.layers = nn.Sequential()
        for n, v in enumerate(layer_dict.values()):
            in_dim, out_dim, pooling = get_default_parameter(
                n, 
                len(layer_dict), 
                data_shape[0],
                dim_hidden, 
                num_class)
            layer = FuntionalDenseLayer(
                basis=v.get('basis'),
                in_dim=v.get('in_dim', in_dim),
                out_dim=v.get('out_dim', out_dim),
                data_shape=data_shape[1],
                activation=v.get('activation'),
                pooling=v.get('pooling', pooling),
                residual=v.get('residual', False),
                mode=v.get('mode'),
                device=device
                )
            self.layers.append(layer)

    def forward(self, x):
        ret = self.layers(x)
        return ret


def get_default_parameter(layer_index, num_layer, input_dim, dim_hidden, num_class):
    if layer_index == 0:
        in_dim = input_dim
        out_dim = dim_hidden
        pooling = False
    elif layer_index == num_layer - 1:
        in_dim = dim_hidden
        out_dim = num_class
        pooling = True
    else:
        in_dim = dim_hidden
        out_dim = dim_hidden
        pooling = False
    return in_dim, out_dim, pooling
    
