from torch.nn.functional import relu
import matplotlib.pyplot as plt
from pathlib import Path

import json

from basis import get_basis


def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)


def plot_exp34():
    result_path = Path(__file__).parents[1] / 'result'
    exp3_ret, exp4_ret = list(), list()
    for activation in ['linear', 'sigmoid']:
        exp3_line, exp4_line = list(), list()
        for size in ['small', 'medium', 'large', 'full']:
            exp3_path = result_path / 'exp3' / f'{size}_{activation}_bci.json'
            exp4_path = result_path / 'exp4' / f'{size}_{activation}_bci.json'
            exp3_data = load_json(exp3_path)
            exp4_data = load_json(exp4_path)
            exp3_line.append((exp3_data['result']['mean'], exp3_data['result']['mean']))
            exp4_line.append((exp4_data['result']['mean'], exp4_data['result']['mean']))
        exp3_ret.append(exp3_line)
        exp4_ret.append(exp4_line)
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    for i, (data, title) in enumerate(zip([exp3_ret, exp4_ret], ['Channel Size Effect', 'Dataset Size Effect'])):
        ax[i].set_title(title, fontsize=32)
        ax[i].set_xlabel('Size', fontsize=24)
        ax[i].set_xticks(range(len(data[0])))
        ax[i].set_xticklabels(['Small', 'Medium', 'Large', 'Full'], fontsize=20)
        ax[i].tick_params(axis='y', labelsize=20)
        ax[i].plot(['Small', 'Medium', 'Large', 'Full'], [i[0] for i in data[0]], label='Linear', marker='o', lw=4.0, markersize=12, color='k', linestyle='--')
        ax[i].plot(['Small', 'Medium', 'Large', 'Full'], [i[0] for i in data[1]], label='Non Linear', marker='*', lw=4.0, markersize=12, color='k', linestyle='-')
    ax[0].set_ylabel('Accuracy', fontsize=24)
    ax[1].legend(fontsize=20, loc='lower right')
    plt.tight_layout()
    plt.savefig(result_path / 'exp3_4_plot.png')


def plot_nonlinearity():
    basis = get_basis('fourier', 10, 100, 'cpu')
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))

    ax[0].plot(basis[1].numpy(), lw=4.0, color='k', linestyle='-')
    ax[0].plot(basis[2].numpy(), lw=4.0, color='k', linestyle='--')
    ax[0].set_xticks([])
    ax[0].set_yticks([])
    ax[0].set_title('Before ReLU Activation', fontsize=24)

    ax[1].plot(relu(basis[1]).numpy(), label=f'Hidden State 1', lw=4.0, color='k', linestyle='-')
    ax[1].plot(relu(basis[2]).numpy(), label=f'Hidden State 2', lw=4.0, color='k', linestyle='--')
    ax[1].set_xticks([])
    ax[1].set_yticks([])
    ax[1].set_title('After ReLU Activation', fontsize=24)
    ax[1].set_ylim(ax[0].get_ylim())

    plt.legend(fontsize=20, loc='lower right')
    plt.savefig('nonlinear.png')

if __name__ == "__main__":
    plot_nonlinearity()