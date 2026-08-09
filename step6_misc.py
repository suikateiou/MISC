import time

import pandas as pd
import numpy as np
import torch
from econml.grf import CausalForest
import os
from confs.conf_simulation import *

from src.MISC.qrist import QRIST, predict_odds_numerator, predict_p
from src.MISC.or_net_new import OREstimator
from src.MISC.p_net import PNet
from econml.metalearners import TLearner
from sklearn.linear_model import PoissonRegressor


def run_q(or_ckpt, p_ckpt, Tmax=29, n_htes=100):
    train_data_path = 'data/%s/s3_shadow/delta1_train.npz' % dataset
    train_data = np.load(train_data_path)
    train_data_x = train_data['xc']
    train_data_z = train_data['z']
    train_data_w = train_data['w']
    train_data_y = train_data['y']
    train_data_d = train_data['delta']
    x_features = [f'X{i + 1}' for i in range(train_data_x.shape[1])]
    z_features = [f'Z{i + 1}' for i in range(train_data_z.shape[1])]
    train_df = pd.DataFrame(
        data=np.concatenate((train_data_x, train_data_z), axis=1),
        columns=x_features + z_features
    )
    train_df['W'] = train_data_w
    train_df['Y'] = train_data_y
    train_df['D'] = train_data_d
    train_df = train_df.astype('float64')

    impute_data_path = 'data/%s/s3_shadow/delta0_train.npz' % dataset
    impute_data = np.load(impute_data_path)
    impute_data_x = np.concatenate((train_data_x, impute_data['xc']), axis=0)
    impute_data_z = np.concatenate((train_data_z, impute_data['z']), axis=0)
    impute_data_w = np.concatenate((train_data_w, impute_data['w']), axis=0)
    impute_data_y = np.concatenate((train_data_y, impute_data['y']), axis=0)
    impute_data_d = np.concatenate((train_data_d, impute_data['delta']), axis=0)

    impute_df = pd.DataFrame(
        data=np.concatenate((impute_data_x, impute_data_z), axis=1),
        columns=x_features + z_features
    )
    impute_df['W'] = impute_data_w
    impute_df['Y'] = impute_data_y
    impute_df['D'] = impute_data_d
    impute_df = impute_df.astype('float64')

    n_patients = 5000
    n_imputations = 100
    n_jobs = 3
    q_recursion_steps = 3

    output_dir = 'data/%s/' % dataset

    adms_censoring_idx = train_df[train_df['Y'] > Tmax].index
    train_df.loc[adms_censoring_idx, 'Y'] = Tmax
    train_df.loc[adms_censoring_idx, 'D'] = 0

    or_model = OREstimator(dim_xc_rep=train_data_x.shape[1], dim_z=train_data_z.shape[1],
                           dim_w=train_data_w.shape[1], dim_y=train_data_y.shape[1], device=device)

    ckpt_path = 'saved/%s/extrapolation/seed_%d/%s' % (dataset, seed, or_ckpt)

    model_ckpt = torch.load(ckpt_path)
    or_model.load_state_dict(model_ckpt['model'])

    odds_y_train = predict_odds_numerator(or_model, np.concatenate((train_data_x, train_data_w), axis=1), train_data_y)

    p_model = PNet(dim_in=dim_xc_rep + train_data_w.shape[1],
                   dim_out=1,
                   layer_num=3,
                   device=device).to(device)

    ckpt_path = 'saved/%s/pnet/seed_%d/%s' % (dataset, seed, p_ckpt)

    model_ckpt = torch.load(ckpt_path)
    p_model.load_state_dict(model_ckpt['model'])

    p1 = predict_p(p_model, train_data_x, train_data_w)

    weights = 1 + odds_y_train * (1 - p1) / (p1 + 1e-4)

    trees_kwargs = {'splitter': 'random'}

    ci = QRIST(Tmax=Tmax, p_model=p_model, or_model=or_model, event_col='D', duration_col='Y', treatment_col='W')
    ci.fit(train_df=train_df, impute_df=impute_df, x_features=x_features, z_features=z_features,
           q_recursion_steps=q_recursion_steps,
           n_imputations=n_imputations, weights=weights.ravel().astype(np.float64),
           treatment_col='W', n_jobs=n_jobs,
           output_dir=output_dir,
           validate_min_samples_leaf=False, trees_kwargs=trees_kwargs)

    imputed_df = ci.impute_censored(impute_df, features=x_features + z_features, treatment_col=ci.treatment_col,
                                    n_samples=n_htes)

    imputed_idx = impute_df[(impute_df[ci.event_col] == 0) &
                            (impute_df[ci.duration_col] < ci.Tmax)].index
    not_imputed_idx = impute_df[~impute_df.index.isin(imputed_idx)].index

    for ii in range(n_htes):
        imputed_df[f"Di{ii}"] = imputed_df[ci.event_col]
        imputed_df.loc[imputed_idx, f"Di{ii}"] = 1
        isTmax = imputed_df[imputed_df[f"Ti{ii}"] == ci.Tmax].index
        imputedTmax = isTmax.intersection(imputed_idx)
        imputed_df.loc[imputedTmax, f"Di{ii}"] = 0

    imputed_df.loc[not_imputed_idx, [f'Ti{ii}' for ii in range(n_htes)]] = np.repeat(
        np.expand_dims(imputed_df.loc[not_imputed_idx, ci.duration_col].values, axis=1), n_htes, axis=1)

    imputed_df.loc[impute_df.index].to_csv(os.path.join(output_dir, f'n_{n_patients}_seed_{seed}_sicsa_imputed.csv'))


def run(Tmax=29, n_htes=100):
    n_patients = 5000
    output_dir = 'data/%s/' % dataset
    train_df = pd.read_csv(os.path.join(output_dir, f'n_{n_patients}_seed_{seed}_sicsa_imputed.csv'))
    test_data_path = 'data/%s/s3_shadow/test.npz' % dataset
    test_data = np.load(test_data_path)
    test_data_x = test_data['xc']
    test_data_z = test_data['z']
    test_data_d = test_data['cate']
    features = [f'X{i + 1}' for i in range(test_data_x.shape[1])] + [f'Z{i + 1}' for i in range(test_data_z.shape[1])]
    test_df = pd.DataFrame(
        np.concatenate((test_data_x, test_data_z), axis=1),
        columns=features
    )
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

        t_learner = TLearner(
            models=PoissonRegressor(max_iter=1000)
        )
        t_learner.fit(Y_train, W_train, X=X_train)
        predictions = t_learner.effect(X_test)
        test_df[f"HTE_{i}"] = predictions

    htes = [f"HTE_{i}" for i in range(n_htes)]

    test_df["MEAN_HTE"] = test_df[htes].mean(axis=1)

    output_path = os.path.join(output_dir, f"n_{n_patients}_seed_{seed}_sicsa_test_with_htes.csv")
    test_df.to_csv(output_path)


def pehe():
    output_dir = 'data/%s/' % dataset
    n_patients = 5000
    test_df = pd.read_csv(os.path.join(output_dir, f"n_{n_patients}_seed_{seed}_sicsa_test_with_htes.csv"))
    cate = test_df['CATE']
    hte = test_df['MEAN_HTE']

    diff = cate - hte

    mse1 = np.mean(diff ** 2)
    pehe1 = np.sqrt(mse1)

    if pehe1 < 10:
        print(pehe1)
    else:
        filtered_diff = diff[np.abs(diff) <= 1000]
        filtered_mse1 = np.mean(filtered_diff ** 2)
        pehe1 = np.sqrt(filtered_mse1)
        print(pehe1)
    return pehe1


if __name__ == "__main__":
    pehe_list = []
    for i in range(5):
        s = time.time()
        run_q('model-xxx.pt', 'model-xxx.pt', 5, 100)
        e = time.time()
        print("Imputation time: ", e - s)
        pehe_list.append(pehe())
    pehe_array = np.array(pehe_list)
    mean = np.mean(pehe_array)
    std = np.std(pehe_list)
    print(mean, std)
