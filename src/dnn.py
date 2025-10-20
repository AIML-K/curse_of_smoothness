import torch
from torch import nn

from typing import Callable, Optional


class DeepNeuralNetwork(nn.Module):
    def __init__(
            self,
            input_dim: tuple[int, int],
            activation: Callable,
            num_hidden_layers: int,
            hidden_dim: Optional[int],
            output_dim: Optional[int]
            ):
        super().__init__()
        self.activation = activation
        input_layer = nn.Linear(
            in_features=input_dim,
            out_features=hidden_dim
        )
        self.layers = nn.Sequential()
        self.layers.append(input_layer)
        for _ in range(num_hidden_layers-1):
            self.layers.append(nn.Linear(
                in_features=hidden_dim,
                out_features=hidden_dim
            ))
        self.output_layer = nn.Linear(
            in_features=hidden_dim,
            out_features=output_dim
        )
        self.layers.append(self.output_layer)

    def forward(self, x):
        x = x.view(x.shape[0], -1)
        for layer in self.layers[:-1]:
            x = layer(x)
            x = self.activation(x)
        x = self.output_layer(x)
        return x
