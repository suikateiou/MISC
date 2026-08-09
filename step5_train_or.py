import os
import random
import time

import torch

from confs.conf_simulation import *

from torch import nn, optim
from torch.utils.data import DataLoader
from util.data_loader import *
from src.MISC.or_net_new import OREstimator

torch.autograd.set_detect_anomaly(True)


def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def initialize_weights(m):
    if hasattr(m, 'weight') and m.weight.dim() > 1:
        nn.init.kaiming_uniform(m.weight.data)


def run(xw_ckpt, xwz_ckpt):
    set_seed(seed)

    seed_folder = 'saved/%s/extrapolation/seed_%d' % (dataset, seed)
    if not os.path.exists(seed_folder):
        os.mkdir(seed_folder)

    train_data_path_d1 = 's3_shadow/delta1_train.npz'
    train_data_set_d1 = CausalDataset(dataset, train_data_path_d1).raw_data
    xc1_train = train_data_set_d1['xc']
    z1_train = train_data_set_d1['z']
    y1_train = train_data_set_d1['y']
    w1_train = train_data_set_d1['w']

    val_data_path_d1 = 's3_shadow/delta1_validation.npz'
    val_data_set_d1 = CausalDataset(dataset, val_data_path_d1).raw_data
    xc1_val = val_data_set_d1['xc']
    z1_val = val_data_set_d1['z']
    y1_val = val_data_set_d1['y']
    w1_val = val_data_set_d1['w']

    train_data_path_d0 = 's3_shadow/delta0_train.npz'
    train_data_set_d0 = CausalDataset(dataset, train_data_path_d0).raw_data
    xc0_train = train_data_set_d0['xc']
    z0_train = train_data_set_d0['z']
    w0_train = train_data_set_d0['w']

    val_data_path_d0 = 's3_shadow/delta0_validation.npz'
    val_data_set_d0 = CausalDataset(dataset, val_data_path_d0).raw_data
    xc0_val = val_data_set_d0['xc']
    z0_val = val_data_set_d0['z']
    w0_val = val_data_set_d0['w']

    model = OREstimator(dim_xc_rep=dim_xc_rep,
                        dim_z=train_data_set_d1['z'].shape[1],
                        dim_w=train_data_set_d1['w'].shape[1],
                        dim_y=train_data_set_d1['y'].shape[1],
                        device=device)

    xw_path = 'saved/%s/pnet/seed_%d/%s' % (dataset, seed, xw_ckpt)
    xwz_path = 'saved/%s/pnet_z/seed_%d/%s' % (dataset, seed, xwz_ckpt)
    model.load_p_nets(xw_path, xwz_path)

    print(f'The model has {count_parameters(model):,} trainable parameters')
    model.apply(initialize_weights)

    optimizer = optim.Adam(model.parameters(), lr=or_lr)

    or_true, or_true_val = model.fit_odds(xc1_train, w1_train, z1_train, xc1_val, w1_val, z1_val)

    or_train_dataset = SelectionDataset(np.concatenate((xc1_train, w1_train), axis=1),
                                        y1_train, or_true)
    train_loader = DataLoader(or_train_dataset, batch_size=or_batch_size, shuffle=True)

    or_val_dataset = SelectionDataset(np.concatenate((xc1_val, w1_val), axis=1),
                                      y1_val, or_true_val)
    val_loader = DataLoader(or_val_dataset, batch_size=or_batch_size, shuffle=True)

    mse_func = nn.MSELoss()

    best_val_loss = None
    best_loss_list = []

    for epoch in range(or_epochs):
        model.train()
        loss_or_sum = 0
        for batch in train_loader:
            feature, y, odds_label = batch
            feature = feature.to(device)
            y = y.to(device)
            odds_label = odds_label.to(device)

            odds_hat = model(feature, y)
            loss_or = mse_func(odds_hat.float(), odds_label.float())

            optimizer.zero_grad()
            loss_or.backward()
            optimizer.step()

            loss_or_sum += loss_or

        train_loss = loss_or_sum / len(train_loader)

        model.eval()
        loss_or_sum = 0
        with torch.no_grad():
            for index, batch in enumerate(val_loader):
                feature, y, odds_label = batch
                feature = feature.to(device)
                y = y.to(device)
                odds_label = odds_label.to(device)

                odds_hat = model(feature, y)

                loss_or = mse_func(odds_hat.float(), odds_label.float())
                loss_or_sum += loss_or

            val_loss = loss_or_sum / len(val_loader)

            print(f'Epoch: {epoch + 1} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}')

            if best_val_loss is None or val_loss < best_val_loss:
                best_val_loss = val_loss
                ckpt = {
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict()
                }
                filename = 'model-%.4f.pt' % best_val_loss
                torch.save(ckpt, seed_folder + '/' + filename)

                best_loss_list.append(val_loss.item())

                if len(best_loss_list) > best_list_len:
                    del_loss = best_loss_list.pop(0)
                    del_path = seed_folder + '/model-%.4f.pt' % del_loss
                    if os.path.exists(del_path):
                        os.remove(del_path)


if __name__ == '__main__':
    s = time.time()
    run(xw_ckpt='model-xxx.pt', xwz_ckpt='model-xxx.pt')
    e = time.time()
    print(e - s)
