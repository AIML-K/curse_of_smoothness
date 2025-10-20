from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader
from torch.nn import CrossEntropyLoss, MSELoss
from torch.autograd import grad
import torch
import numpy as np
import json

from src.data import CustomDataset


cat_loss = CrossEntropyLoss()
reg_loss = MSELoss()
    

def linear(x):
    return x
    

def train(model, optimizer, train_loader, cls=True, y_info=None):
    loss_list = list()
    model.train()
    for batch_X, batch_y in train_loader:
        batch_X.to('cuda')
        batch_y.to('cuda')
        if cls:
            pred = model(batch_X)
            loss = cat_loss(pred, batch_y)
        else:
            pred = model(batch_X)
            pred_std = (pred - y_info[0]) / y_info[1]
            y_std = (batch_y - y_info[0]) / y_info[1]
            loss = reg_loss(pred_std, y_std.unsqueeze(1))
            loss_real = reg_loss(pred, batch_y.unsqueeze(1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_list.append(loss.item() if cls else loss_real.item())


def test(model, test_loader, cls=True, y_info=None):
    loss_list = list()
    pred_list = list()
    label_list = list()
    model.eval()
    for batch_X, batch_y in test_loader:
        with torch.no_grad():
            pred = model(batch_X)
            if cls:
                loss = cat_loss(pred, batch_y)
            else:
                pred = model(batch_X)
                pred_std = (pred - y_info[0]) / y_info[1]
                y_std = (batch_y - y_info[0]) / y_info[1]
                loss = reg_loss(pred_std, y_std.unsqueeze(1))
                loss_real = reg_loss(pred, batch_y.unsqueeze(1))
            loss_list.append(loss.item() if cls else loss_real.item())
            pred_list.extend(pred.argmax(dim=1).tolist())
            label_list.extend(batch_y.tolist())
    if cls:
        return accuracy_score(label_list, pred_list)
    else:
        return np.mean(loss_list)
    

def get_gradient(model, test_loader):
    grad_dict = dict()
    model.eval()
    for batch_X, batch_y in test_loader:
        pred = model(batch_X)
        loss = cat_loss(pred, batch_y)
        loss.backward()
        for n, layer in enumerate(model.layers):
            if n not in  grad_dict.keys():
                grad_dict[n] = list()
            gradient = layer.weight.grad
            grad_dict[n].append(gradient)
    for n in grad_dict.keys():
        grad_dict[n] = [i.detach().cpu().numpy() for i in grad_dict[n]]
        grad_dict[n] = np.sum(grad_dict[n], axis=0)
    return grad_dict


def get_feature(model, test_loader):
    feature_dict = dict()
    feature_dict[0] = list()
    model.eval()
    for batch_X, batch_y in test_loader:
        feature = batch_X
        feature_dict[0].append(feature)
        for n, layer in enumerate(model.layers):
            if n+1 not in  feature_dict.keys():
                feature_dict[n+1] = list()
            feature = layer(feature)
            feature_dict[n+1].append(feature)
    for n in feature_dict.keys():
        feature_dict[n] = [i.detach().cpu().numpy() for i in feature_dict[n]]
        feature_dict[n] = np.concatenate(feature_dict[n], axis=0)
    return feature_dict


def get_feature2(model, test_loader):
    feature_dict = dict()
    feature_dict[0] = list()
    model.eval()
    for batch_X, batch_y in test_loader:
        feature = batch_X.view(batch_X.shape[0], -1)
        feature_dict[0].append(feature)
        for n, layer in enumerate(model.layers):
            if n+1 not in  feature_dict.keys():
                feature_dict[n+1] = list()
            feature = layer(feature)
            feature_dict[n+1].append(feature)
    for n in feature_dict.keys():
        feature_dict[n] = [i.detach().cpu().numpy() for i in feature_dict[n]]
        feature_dict[n] = np.concatenate(feature_dict[n], axis=0)
    return feature_dict


def prepare_dataloader(X, y, train_idx, test_idx, batch_size=32):
    train_idx2, valid_idx = train_test_split(train_idx, test_size=0.4, shuffle=True, random_state=0)
    X_train, X_valid, X_test, y_train, y_valid, y_test = X[train_idx2], X[valid_idx], X[test_idx], y[train_idx2], y[valid_idx], y[test_idx]
    train_dataset = CustomDataset(X_train, y_train)
    valid_dataset = CustomDataset(X_valid, y_valid)
    test_dataset = CustomDataset(X_test, y_test)
    train_loader = DataLoader(train_dataset, batch_size=batch_size)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    return train_loader, valid_loader, test_loader


def lipshitz(x, y):
    max_lip = 0
    for n, (x1, y1) in enumerate(zip(x, y)):
        for x2, y2 in zip(x[n+1:], y[n+1:]):
            lip = abs(y2 - y1) / (x2 - x1)
            if lip > max_lip:
                max_lip = lip
    return max_lip


def write_json(res, path) :
    with open(path, 'w', encoding = 'UTF-8') as f:
        json.dump(res, f, indent = 4)
        f.close()


def load_json(path):
    with open(path, 'r', encoding='UTF-8') as f:
        return json.load(f)