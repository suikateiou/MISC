from src.MISTR.qrist import QRIST
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
import os
import numpy as np
from confs.conf_simulation import *


def run(Tmax=29, n_htes=100):
    train_data_path = 'data/%s/s1_raw/all_train.npz' % dataset
    train_data = np.load(train_data_path)
    train_data_x = train_data['x']
    train_data_w = train_data['w']
    train_data_y = train_data['y']
    train_data_d = train_data['delta']
    features = [f'X{i + 1}' for i in range(train_data_x.shape[1])]
    train_df = pd.DataFrame(
        data=train_data_x,
        columns=features
    )
    train_df['W'] = train_data_w
    train_df['Y'] = train_data_y
    train_df['D'] = train_data_d

    n_patients = 5000
    n_imputations = 100
    n_jobs = 3
    q_recursion_steps = 3

    output_dir = 'data/%s/' % dataset

    # np.random.seed(seed)

    adms_censoring_idx = train_df[train_df['Y'] > Tmax].index
    train_df.loc[adms_censoring_idx, 'Y'] = Tmax
    train_df.loc[adms_censoring_idx, 'D'] = 0

    trees_kwargs = {'splitter': 'random'}#, 'min_observed_leaf': 15}

    ci = QRIST(Tmax=Tmax, event_col='D', duration_col='Y', treatment_col='W')
    ci.fit(train_df=train_df, features=features, q_recursion_steps=q_recursion_steps,
           n_imputations=n_imputations, treatment_col='W', n_jobs=n_jobs,
           output_dir=output_dir,
           validate_min_samples_leaf=False, trees_kwargs=trees_kwargs)

    imputed_df = ci.impute_censored(train_df, features=features, treatment_col=ci.treatment_col,
                                    n_samples=n_htes)

    imputed_idx = train_df[(train_df[ci.event_col] == 0) &
                              (train_df[ci.duration_col] < ci.Tmax)].index
    not_imputed_idx = train_df[~train_df.index.isin(imputed_idx)].index

    for ii in range(n_htes):
        imputed_df[f"Di{ii}"] = imputed_df[ci.event_col]
        imputed_df.loc[imputed_idx, f"Di{ii}"] = 1
        isTmax = imputed_df[imputed_df[f"Ti{ii}"] == ci.Tmax].index
        imputedTmax = isTmax.intersection(imputed_idx)
        imputed_df.loc[imputedTmax, f"Di{ii}"] = 0

    imputed_df.loc[not_imputed_idx, [f'Ti{ii}' for ii in range(n_htes)]] = np.repeat(
        np.expand_dims(imputed_df.loc[not_imputed_idx, ci.duration_col].values, axis=1), n_htes, axis=1)

    imputed_df.loc[train_df.index].to_csv(os.path.join(output_dir, f'n_{n_patients}_seed_{seed}_imputed.csv'))


if __name__ == "__main__":
    run(2, 50)
