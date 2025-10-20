from pathlib import Path
import pandas as pd
import numpy as np
import json
import os

from src.utils import write_json


def load_json(path):
    with open(path, 'r', encoding='UTF-8') as f:
        return json.load(f)
    

def result():
    dataset = 'bci'
    result_path = Path(__file__).parents[0] / 'result'
    result_dict = dict()
    dnn_1 = load_json(result_path / 'dnn' / '1layer' / f'{dataset}.json')
    dnn_3 = load_json(result_path / 'dnn' / '3layer' / f'{dataset}.json')
    dnn_5 = load_json(result_path / 'dnn' / '5layer' / f'{dataset}.json')
    fnn_1h = load_json(result_path / 'fnn' / '1layer' / f'{dataset}_H.json')
    fnn_3h = load_json(result_path / 'fnn' / '3layer' / f'{dataset}_H.json')
    fnn_5h = load_json(result_path / 'fnn' / '5layer' / f'{dataset}_H.json')
    fnn_1r = load_json(result_path / 'fnn' / '1layer' / f'{dataset}_R.json')
    fnn_3r = load_json(result_path / 'fnn' / '3layer' / f'{dataset}_R.json')
    fnn_5r = load_json(result_path / 'fnn' / '5layer' / f'{dataset}_R.json')
    experiments = {'dnn_1layer':dnn_1, 
                   'dnn_3layer':dnn_3, 
                   'dnn_5layer':dnn_5, 
                   'fnn_1layer_h': fnn_1h, 
                   'fnn_3layer_h': fnn_3h, 
                   'fnn_5layer_h': fnn_5h, 
                   'fnn_1layer_r': fnn_1r,
                   'fnn_3layer_r': fnn_3r,
                   'fnn_5layer_r': fnn_5r}
    for name, exp in experiments.items():
        inner_dict = dict()
        for activation in ['relu', 'sigmoid']:
            score_list = list()
            for lr in [0.1, 0.05, 0.01, 0.005]:
                tmp = list()
                for fold in range(5):
                    ret = eval(exp[activation][f'lr:{lr}'][f'fold:{fold}'])[::-1]
                    eval_score = np.array([i[1] for i in ret])
                    test_score = np.array([i[2] for i in ret])
                    max_eval_idx = np.argmax(eval_score)
                    max_eval_score = eval_score[max_eval_idx]
                    max_test_score = test_score[max_eval_idx]
                    tmp.append((max_eval_score, max_test_score))
                score_list.append((lr, np.mean([i[0] for i in tmp]), np.mean([i[1] for i in tmp]), np.std([i[0] for i in tmp])))
            max_idx = np.argmax([i[1] for i in score_list])
            test_score = (f'lr:{score_list[max_idx][0]}', round(score_list[max_idx][2], 4), round(score_list[max_idx][3], 4))
            inner_dict[activation] = test_score
        result_dict[name] = inner_dict
    write_json(result_dict, result_path / f'{dataset}.json')



if __name__ == "__main__":
    result()