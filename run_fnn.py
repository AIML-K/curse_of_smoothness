from sklearn.model_selection import KFold
from torch.nn.functional import gelu, relu, sigmoid
from torch.optim import AdamW
import torch
import numpy as np
from tqdm import tqdm

from pathlib import Path
import os
import sys

from src.data import get_data
from src.fnn import FunctionalNeuralNetwork
from src.utils import linear, train, test, write_json, prepare_dataloader


ACTIVATION_DICT = {
    'linear': linear,
    'relu': relu,
    'gelu': gelu,
    'sigmoid': sigmoid
    }


if __name__ == "__main__":
    num_epoch = 100
    residual = False
    num_hidden_layers = int(sys.argv[1])
    dataset = sys.argv[2]
    basis = ('fourier', 5)
    result_path = Path(__file__).parents[0] / 'result' / 'fnn' / f'{num_hidden_layers}layer'
    os.makedirs(result_path, exist_ok=True)
    for mode in ['H', 'R']:
        result_dict = dict()
        for activation in ['relu', 'sigmoid']:
            activation_dict = dict()
            for lr in [0.1, 0.05, 0.01, 0.005]:
                lr_dict = dict()
                X, y, _, _ = get_data(data_name=dataset, standardize=True, classify=True)
                kf = KFold(n_splits=5, shuffle=True, random_state=0)

                torch.random.manual_seed(0)
                for n, (train_idx, test_idx) in enumerate(kf.split(X)):
                    score_list = list()
                    train_loader, valid_loader, test_loader = prepare_dataloader(X, y, train_idx, test_idx, batch_size=32)

                    component = {'basis': basis, 'mode': mode, 'activation': ACTIVATION_DICT[activation], 'residual': residual}
                    model_dict = dict()
                    for l in range(num_hidden_layers):
                        model_dict[l] = component
                    model_dict[num_hidden_layers] = {'basis': basis, 'mode': mode, 'activation': linear}
                    model = FunctionalNeuralNetwork(
                        layer_dict=model_dict,
                        data_shape=X.shape[1:],
                        dim_hidden=256,
                        num_class=y.max()+1
                    )
                    optimizer = AdamW(model.parameters(), lr=lr)

                    for ep in tqdm(range(num_epoch), desc=f'[dataset: {dataset}/mode: {mode}/activation: {activation}/lr: {lr}/fold: {n+1}/5]'):
                        train(model, optimizer, train_loader, cls=True)
                        valid_score = test(model, valid_loader, cls=True)
                        test_score = test(model, test_loader, cls=True)
                        score_list.append((ep, round(valid_score, 4), round(test_score, 4)))
                    lr_dict['fold:' + str(n)] = str(score_list)
                activation_dict['lr:' + str(lr)] = lr_dict
            result_dict[activation] = activation_dict
        write_json(result_dict, result_path / f'{dataset}_{mode}.json')