import time

import numpy as np
from confs.conf_simulation import *
from src.CSF.csf import AIPSWTrainer


def run(seed1=seed):
    train_data_path = 'data/%s/s1_raw/all_train.npz' % dataset
    train_data = np.load(train_data_path)
    valid_data_path = 'data/%s/s1_raw/all_validation.npz' % dataset
    valid_data = np.load(valid_data_path)
    test_data_path = '/data/%s/s1_raw/test.npz' % dataset
    test_data = np.load(test_data_path)
    model = AIPSWTrainer()
    model.train(train_data, valid_data, seed1)
    hte = model.inference(test_data['x'])
    if dataset == 'actg':
        hte = np.mean(hte)
        cate = test_data['y'][(test_data['delta'] == 1) & (test_data['w'] == 1)].mean() - test_data['y'][
            (test_data['delta'] == 1) & (test_data['w'] == 0)].mean()
        bias1 = cate - hte
        mse1 = bias1 ** 2
        pehe1 = np.sqrt(mse1)
        return pehe1, bias1
    else:
        cate = test_data['cate']
        mse1 = np.mean((cate - hte) ** 2)
        pehe1 = np.sqrt(mse1)
        return pehe1


if __name__ == "__main__":
    pehe_list = []
    s = time.time()
    for i in range(5):
        pehe = run(i)
        pehe_list.append(pehe)
        print(pehe)
    e = time.time()
    print(e - s)
    pehe_array = np.array(pehe_list)
    mean = np.mean(pehe_array, axis=0)
    std = np.std(pehe_list, axis=0)
    print(mean, std)
