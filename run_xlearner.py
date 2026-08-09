import time

import pandas as pd
import numpy as np
from econml.grf import CausalForest
import os
from confs.conf_simulation import *
from confs.conf_weak import *
from run_qrist import run as run_q
from causalml.inference.meta import BaseTRegressor, BaseXRegressor
from xgboost import XGBRegressor


def run(Tmax=29, n_htes=100):
    n_patients = 5000
    output_dir = 'data/%s/' % dataset
    train_df = pd.read_csv(os.path.join(output_dir, f'n_{n_patients}_seed_{seed}_imputed.csv'))
    test_data_path = 'data/%s/s1_raw/test.npz' % dataset
    test_data = np.load(test_data_path)
    test_data_x = test_data['x']
    features = [f'X{i + 1}' for i in range(test_data_x.shape[1])]
    test_df = pd.DataFrame(
        data=test_data_x,
        columns=features
    )
    if dataset == 'actg':
        test_data_d = test_data['delta']
        test_data_w = test_data['w']
        test_data_y = test_data['y']
        test_df['W'] = test_data_w
        test_df['Y'] = test_data_y
        test_df['D'] = test_data_d
    else:
        test_data_d = test_data['cate']
        test_df['CATE'] = test_data_d

    for col in range(n_htes):
        ti_col = f"Ti{col}"
        di_col = f"Di{col}"
        adms_censoring_index = train_df[ti_col] >= Tmax
        train_df.loc[adms_censoring_index, ti_col] = Tmax
        train_df.loc[adms_censoring_index, di_col] = 1

    X_train = train_df[features]
    W_train = train_df["W"].values
    X_test = test_df[features]

    for i in range(n_htes):
        if i % 50 == 0:
            print(f"Iteration {i}")

        di_col = f"Di{i}"
        if train_df[di_col].sum() != len(train_df):
            print(f"Check column {di_col} got {train_df[di_col].sum()} ones instead of {len(train_df)}")

        Y_train = train_df[f"Ti{i}"].values

        cf = BaseXRegressor(learner=XGBRegressor())
        cf.fit(X_train, W_train, Y_train)

        predictions = cf.predict(X_test)
        test_df[f"HTE_{i}"] = predictions

    htes = [f"HTE_{i}" for i in range(n_htes)]
    test_df["MEAN_HTE"] = test_df[htes].mean(axis=1)

    output_path = os.path.join(output_dir, f"n_{n_patients}_seed_{seed}_xlearner_test_with_htes.csv")
    test_df.to_csv(output_path)


def pehe():
    output_dir = 'MISC/data/%s/' % dataset
    n_patients = 5000
    test_df = pd.read_csv(os.path.join(output_dir, f"n_{n_patients}_seed_{seed}_xlearner_test_with_htes.csv"))
    cate = test_df['CATE']
    hte = test_df['MEAN_HTE']
    mse1 = np.mean((cate - hte) ** 2)
    pehe1 = np.sqrt(mse1)
    return pehe1

def ate():
    output_dir = 'MISC/data/%s/' % dataset
    n_patients = 5000
    test_df = pd.read_csv(os.path.join(output_dir, f"n_{n_patients}_seed_{seed}_xlearner_test_with_htes.csv"))
    cate = test_df[(test_df['D'] == 1) & (test_df['W'] == 1)]['Y'].mean() - test_df[(test_df['D'] == 1) & (test_df['W'] == 0)]['Y'].mean()
    hte = test_df[(test_df['D'] == 1)]['MEAN_HTE'].mean()
    bias = hte - cate
    mse1 = bias ** 2
    pehe1 = np.sqrt(mse1)
    print(pehe1, bias)
    return pehe1, bias


if __name__ == "__main__":
    pehe_list = []
    for i in range(5):
        s = time.time()
        run_q(5, 100)
        run(5, 100)
        e = time.time()
        print(e - s)
        pehe_list.append(pehe())
    pehe_array = np.array(pehe_list)
    mean = np.mean(pehe_array, axis=0)
    std = np.std(pehe_list, axis=0)
    print(mean, std)
