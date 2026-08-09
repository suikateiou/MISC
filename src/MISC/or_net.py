import torch
import torch.nn as nn
import numpy as np
from sklearn.neighbors import KernelDensity
from util.data_loader import SelectionDataset


def conditional_kde(kde_joint, kde_marginal, joint, marginal):
    pred_joint = kde_joint.score_samples(joint).reshape(-1, 1)
    pred_marginal = kde_marginal.score_samples(marginal).reshape(-1, 1)
    pred_conditional = np.exp(pred_joint - pred_marginal)
    pred_conditional = np.clip(pred_conditional, 1e-3, 1)
    return pred_conditional


class ORNet(nn.Module):
    def __init__(self, dim_in, dim_out, layer_num):
        super(ORNet, self).__init__()
        self.mlp = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim_in - (dim_in - dim_out) * i // layer_num,
                          dim_in - (dim_in - dim_out) * (i + 1) // layer_num),
                nn.BatchNorm1d(dim_in - (dim_in - dim_out) * (i + 1) // layer_num),
                nn.ReLU(),
            ) for i in range(layer_num)
        ])
        self.output_layer = nn.Linear(dim_out, 1)
        self.output_label_layer = nn.Softplus()

    def forward(self, xc, y):
        feature = torch.cat((xc, y), dim=1)
        x_rep = feature.to(torch.float32)
        for layer in self.mlp:
            x_rep = layer(x_rep)
        label = self.output_layer(x_rep)
        label = self.output_label_layer(label)
        return label


class OREstimator(nn.Module):
    def __init__(self, dim_xc_rep, dim_y, kernel, bandwidth, device):
        super(OREstimator, self).__init__()

        self.device = device

        self.kde_xc_z1 = KernelDensity(kernel=kernel, bandwidth=bandwidth)
        self.kde_xc1 = KernelDensity(kernel=kernel, bandwidth=bandwidth)

        self.kde_xc_z0 = KernelDensity(kernel=kernel, bandwidth=bandwidth)
        self.kde_xc0 = KernelDensity(kernel=kernel, bandwidth=bandwidth)

        self.or_model = ORNet(dim_in=dim_xc_rep+dim_y+1,
                              dim_out=2,
                              layer_num=3).to(device)

    def fit_odds(self, xc1_train, z1_train, xc1_val, z1_val, xc0_train, z0_train, xc0_val, z0_val):
        # f(Z|Xc, delta)
        input_d0_train = np.concatenate((xc0_train, z0_train), axis=1)
        self.kde_xc_z0.fit(input_d0_train)
        self.kde_xc0.fit(xc0_train)

        input_d1_train = np.concatenate((xc1_train, z1_train), axis=1)
        self.kde_xc_z1.fit(input_d1_train)
        self.kde_xc1.fit(xc1_train)

        input_d0_val = np.concatenate((xc0_val, z0_val), axis=1)
        input_d1_val = np.concatenate((xc1_val, z1_val), axis=1)
        print("Log likelihood of P(Z|Xc,delta=0) on train set: ", self.kde_xc_z0.score(input_d0_train))
        print("Log likelihood of P(Z|Xc,delta=0) on valid set: ", self.kde_xc_z0.score(input_d0_val))
        print("-" * 50)
        print("Log likelihood of P(Xc|delta=0) on train set: ", self.kde_xc0.score(xc0_train))
        print("Log likelihood of P(Xc|delta=0) on valid set: ", self.kde_xc0.score(xc0_val))
        print("=" * 50)
        print("Log likelihood of P(Z|Xc,delta=1) on train set: ", self.kde_xc_z1.score(input_d1_train))
        print("Log likelihood of P(Z|Xc,delta=1) on valid set: ", self.kde_xc_z1.score(input_d1_val))
        print("-" * 50)
        print("Log likelihood of P(Xc|delta=1) on train set: ", self.kde_xc1.score(xc1_train))
        print("Log likelihood of P(Xc|delta=1) on valid set: ", self.kde_xc1.score(xc1_val))
        print("=" * 50)

        # E[OR(Xc,Y)|X, Z, delta=1] = f(Z|X, delta=1) / f(Z|X, delta=0)
        pred_z0 = conditional_kde(self.kde_xc_z0, self.kde_xc0, np.concatenate((xc1_train, z1_train), axis=1), xc1_train)
        pred_z1 = conditional_kde(self.kde_xc_z1, self.kde_xc1, np.concatenate((xc1_train, z1_train), axis=1), xc1_train)
        or_true = pred_z0 / pred_z1
        # or_true = np.clip(or_true, None, 100)

        pred_d0_val = conditional_kde(self.kde_xc_z0, self.kde_xc0, np.concatenate((xc1_val, z1_val), axis=1), xc1_val)
        pred_d1_val = conditional_kde(self.kde_xc_z1, self.kde_xc1, np.concatenate((xc1_val, z1_val), axis=1), xc1_val)
        or_true_val = pred_d0_val / pred_d1_val
        # or_true_val = np.clip(or_true_val, None, 100)

        return or_true, or_true_val

    def forward(self, xc, y):
        return self.or_model(xc, y)

