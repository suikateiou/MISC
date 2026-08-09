import torch
import torch.nn as nn
import numpy as np
from src.MISC.p_net import PNet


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
    def __init__(self, dim_xc_rep, dim_z, dim_w, dim_y, device):
        super(OREstimator, self).__init__()

        self.device = device

        self.p_net_xw = PNet(dim_in=dim_xc_rep + dim_w, dim_out=1, layer_num=3, device=device).to(device)

        self.p_net_xwz = PNet(dim_in=dim_xc_rep + dim_w + dim_z, dim_out=1, layer_num=3, device=device).to(device)

        self.or_model = ORNet(dim_in=dim_xc_rep+dim_y+1,
                              dim_out=2,
                              layer_num=3).to(device)

    def load_p_nets(self, xw_ckpt, xwz_ckpt):
        xw_model_ckpt = torch.load(xw_ckpt)
        self.p_net_xw.load_state_dict(xw_model_ckpt['model'])

        xwz_model_ckpt = torch.load(xwz_ckpt)
        self.p_net_xwz.load_state_dict(xwz_model_ckpt['model'])

    def fit_odds(self, xc_train, w_train, z_train, xc_val, w_val, z_val):
        with torch.no_grad():
            self.p_net_xwz.eval()
            self.p_net_xw.eval()

            input_train = np.concatenate((xc_train, z_train), axis=1)
            p_xwz_train = self.p_net_xwz(input_train, w_train)
            p_xw_train = self.p_net_xw(xc_train, w_train)

            p_xwz_train_clipped = torch.clamp(p_xwz_train, min=0.1, max=0.9)
            p_xw_train_clipped = torch.clamp(p_xw_train, min=0.1, max=0.9)

            or_true = (1-p_xwz_train_clipped) / p_xwz_train_clipped * p_xw_train_clipped / (1-p_xw_train_clipped)

            input_val = np.concatenate((xc_val, z_val), axis=1)
            p_xwz_val = self.p_net_xwz(input_val, w_val)
            p_xw_val = self.p_net_xw(xc_val, w_val)

            p_xwz_val_clipped = torch.clamp(p_xwz_val, min=0.1, max=0.9)
            p_xw_val_clipped = torch.clamp(p_xw_val, min=0.1, max=0.9)

            or_true_val = (1-p_xwz_val_clipped) / p_xwz_val_clipped * p_xw_val_clipped / (1-p_xw_val_clipped)

        return or_true, or_true_val

    def forward(self, xc, y):
        return self.or_model(xc, y)

