import torch
from torch.utils.data import Dataset
from skfda.datasets import fetch_growth, fetch_phoneme, fetch_tecator
import numpy as np
from tqdm import tqdm

from typing import Optional
from pathlib import Path
import random


BCI_DICT = {769:0, 770:1, 771:2, 772:3}


class CustomDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def fetch_bci(return_X_y=None):
    data_path = Path(__file__).parents[1] / 'data'
    X = list()
    y = list()
    for subj in tqdm(range(1, 10)):
        data = np.load(data_path / f'A0{subj}T.npz')
        signal = data['s']
        for n, label in enumerate(data['etyp'][:, 0]):
            if label in BCI_DICT.keys():
                begin = data['epos'][n, 0]
                duration = data['edur'][n, 0]
                X.append(signal[begin:begin+duration])
                y.append(BCI_DICT[label])
    return np.array(X), np.array(y)


def fetch_linsep(return_X_y=None):
    X = np.linspace(0, 1, 100)
    np.random.seed(0)
    y = np.random.binomial(1, X)
    X = np.ones((100, 100, 1)) * X.reshape(-1, 1, 1)
    sin = np.sin(np.linspace(0, np.pi, 10)).reshape(1, 10, 1)
    X[y == 1, 20:30] -= 0.1 * sin
    return X, y


DATA_DICT = {'growth': fetch_growth,
             'phoneme': fetch_phoneme,
             'tecator': fetch_tecator,
             'bci': fetch_bci,
             'linsep': fetch_linsep}


def shuffle_data(X, y, seed):
    ret = list(zip(X, y))
    random.seed(seed)
    random.shuffle(ret)
    X = [i[0] for i in ret]
    y = [i[1] for i in ret]
    return np.array(X), np.array(y)
    

def get_data(
        data_name:str,
        standardize: Optional[bool]=True,
        classify: Optional[bool]=True,
        device: Optional[str]='cuda'
        ):
    assert data_name in DATA_DICT.keys()
    X, y = DATA_DICT[data_name](return_X_y=True)
    if data_name not in ['bci', 'linsep']:
        X = X.data_matrix
    X, y = shuffle_data(X, y, seed=0)
    y_mu = None
    y_sigma = None
    if data_name == 'tecator':
        if classify == True:
            y = y[:, 0] >= 20.0
        else:
            y = y[:, 0]
            y_mu = y.mean()
            y_sigma = y.std() 
    elif data_name == 'phoneme':
        X = X[(y == 0) | (y == 1)]
        y = y[(y == 0) | (y == 1)]
    X = torch.tensor(X).transpose(1, 2)
    if standardize:
        X -= X.mean()
        X /= X.std()
    X = X.to(torch.float32).to(device)
    y = torch.tensor(y).to(device)
    if classify:
        y = y.to(torch.long)
    return X, y, y_mu, y_sigma
