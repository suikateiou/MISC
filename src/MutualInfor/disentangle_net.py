import torch
import torch.nn as nn

from src.MutualInfor.mi_estimators import CLUB


class DisentangleNet(nn.Module):

    def __init__(self, dim_x, dim_z, dim_w, dim_y, hidden_size, device):
        super(DisentangleNet, self).__init__()

        self.estimator_name = "CLUB"  # estimator_name in ["NWJ", "MINE", "InfoNCE", "L1OutUB", "CLUB", "CLUBSample"]

        self.device = device
        self.sigma = dim_x + dim_w

        self.zy_mi = eval(self.estimator_name)(dim_z, dim_y, hidden_size).to(device)
        self.xw_mi = eval(self.estimator_name)(dim_x, dim_w, hidden_size).to(device)

        self.relu = torch.nn.ReLU()

    def forward(self, x, w, z, y):
        # conditional independence
        features = torch.cat([x, w], dim=-1)

        random_indices = torch.randperm(features.shape[0])
        features_rand = features[random_indices]
        diff = features - features_rand
        w = torch.exp(-torch.pow(diff, 2) / (2 * self.sigma ** 2))  # RBF kernel weights
        w_soft = torch.nn.functional.softmax(w, dim=0)

        loss_zy = w_soft * self.zy_mi(z, y).to(self.device)

        loss_xw = self.xw_mi(x, w).to(self.device)

        mi_loss = self.relu(loss_xw - loss_zy)

        return mi_loss

    def learning_loss(self, x, w, z, y):
        loss_zy = self.zy_mi.learning_loss(z, y)
        loss_xw = self.xw_mi.learning_loss(x, w)
        lld_loss = loss_xw + loss_zy
        return lld_loss