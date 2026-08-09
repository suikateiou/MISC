import numpy as np
from xgboost import XGBClassifier, XGBRegressor
from sklearn.preprocessing import StandardScaler
# from confs.conf_mimic import *
from confs.conf_actg import *


def train_score(x, y, x_val, y_val, seed1):
    logit_model = XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=3e-4,
        subsample=0.8,
        random_state=seed1
    )
    score_model = logit_model.fit(
        x, y, eval_set=[(x_val, y_val)],
        early_stopping_rounds=5, verbose=10
    )
    return score_model


def train_y(x, y, x_val, y_val, seed1, weight=None):
    ols_model = XGBRegressor(
        n_estimators=100,
        max_depth=5,
        learning_rate=3e-4,
        subsample=0.8,
        random_state=seed1
    )
    if weight is None:
        y_model = ols_model.fit(
            x, y, eval_set=[(x_val, y_val)],
            early_stopping_rounds=5, verbose=10
        )
    else:
        y_model = ols_model.fit(
            x, y, eval_set=[(x_val, y_val)],
            early_stopping_rounds=5, verbose=10,
            sample_weight=weight,
        )
    return y_model


class AIPSWTrainer:
    def __init__(self):
        self._shift_score_model: XGBClassifier = XGBClassifier()
        self._biased_model: XGBRegressor = XGBRegressor()
        self._unbiased_model: XGBRegressor = XGBRegressor()
        self.xt_scaler: StandardScaler = StandardScaler()
        self.t = None
        self.y = None
        self.x = None
        self.s = None
        self.t_val = None
        self.x_val = None
        self.y_val = None
        self.s_val = None

    def train(self, obs_data_train, obs_data_val, seed1=seed):
        self.t = obs_data_train['w']
        self.x = obs_data_train['x']
        self.y = obs_data_train['y']
        self.s = obs_data_train['delta']
        self.t_val = obs_data_val['w']
        self.x_val = obs_data_val['x']
        self.y_val = obs_data_val['y']
        self.s_val = obs_data_val['delta']
        s1_index = np.where(self.s == 1)[0]
        s1_val_index = np.where(self.s_val == 1)[0]
        xt_tr = self.xt_scaler.fit_transform(np.concatenate((self.t, self.x), axis=1))
        xt_val_tr = self.xt_scaler.transform(np.concatenate((self.t_val, self.x_val), axis=1))
        self._shift_score_model = train_score(xt_tr, self.s, xt_val_tr, self.s_val, seed1)

        p_shift = self._shift_score_model.predict_proba(xt_tr)
        p_shift = p_shift[:, 0].reshape(len(p_shift), 1)
        weight = p_shift / (1 - p_shift)
        p_shift_val = self._shift_score_model.predict_proba(xt_val_tr)
        p_shift_val = p_shift_val[:, 0].reshape(len(p_shift_val), 1)
        weight_val = p_shift_val / (1 - p_shift_val)

        self._biased_model = train_y(xt_tr[s1_index], self.y[s1_index], xt_val_tr[s1_val_index], self.y_val[s1_val_index], seed1)
        y_hat = self._biased_model.predict(xt_tr).reshape(-1, 1)
        y_val_hat = self._biased_model.predict(xt_val_tr).reshape(-1, 1)
        debiased_y = self.s * weight * (self.y - y_hat) + y_hat
        debiased_y_val = self.s_val * weight_val * (self.y_val - y_val_hat) + y_val_hat
        self._unbiased_model = train_y(xt_tr, debiased_y, xt_val_tr, debiased_y_val, seed1)

    def inference(self, x):
        xt_tr1 = self.xt_scaler.transform(np.concatenate((np.ones((len(x), 1)), x), axis=1))
        xt_tr0 = self.xt_scaler.transform(np.concatenate((np.zeros((len(x), 1)), x), axis=1))
        y_hat1 = self._unbiased_model.predict(xt_tr1)
        y_hat0 = self._unbiased_model.predict(xt_tr0)
        cate = y_hat1 - y_hat0
        return cate.reshape(-1, 1)
