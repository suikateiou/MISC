import torch
import numpy as np
import torch.nn as nn


class PNet(nn.Module):
    def __init__(self, dim_in, dim_out, layer_num, device):
        super(PNet, self).__init__()
        self.mlp = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim_in - (dim_in - dim_out) * i // layer_num,
                          dim_in - (dim_in - dim_out) * (i + 1) // layer_num),
                nn.BatchNorm1d(dim_in - (dim_in - dim_out) * (i + 1) // layer_num),
                nn.ReLU(),
            ) for i in range(layer_num)
        ])
        self.output_layer = nn.Linear(dim_out, 1)
        self.output_label_layer = nn.Sigmoid()
        self.device = device

    def forward(self, xc, w):
        if isinstance(xc, np.ndarray):
            feature = torch.as_tensor(xc, device=self.device, dtype=torch.float32)
            w = torch.as_tensor(w, device=self.device, dtype=torch.float32)
        else:
            feature = xc.to(self.device, dtype=torch.float32)

        # feature = xc.to(torch.float32)
        x_rep = torch.cat((feature, w), dim=1)
        for layer in self.mlp:
            x_rep = layer(x_rep)
        label = self.output_layer(x_rep)
        label = self.output_label_layer(label)
        return label

