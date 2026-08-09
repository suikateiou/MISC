import os
import random
import time

from confs.conf_simulation import *

from torch import nn, optim
from torch.utils.data import DataLoader
from util.data_loader import *
from src.MISC.p_net import PNet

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


def run():
    set_seed(seed)

    seed_folder = 'saved/%s/pnet_z/seed_%d' % (dataset, seed)
    if not os.path.exists(seed_folder):
        os.mkdir(seed_folder)

    train_data_path_d1 = 's3_shadow/delta1_train.npz'
    train_data_set_d1 = CausalDataset(dataset, train_data_path_d1).raw_data
    xc1_train = train_data_set_d1['xc']
    z1_train = train_data_set_d1['z']
    w1_train = train_data_set_d1['w']

    val_data_path_d1 = 's3_shadow/delta1_validation.npz'
    val_data_set_d1 = CausalDataset(dataset, val_data_path_d1).raw_data
    xc1_val = val_data_set_d1['xc']
    z1_val = val_data_set_d1['z']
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

    model = PNet(dim_in=dim_xc_rep + w1_train.shape[1] + z1_train.shape[1],
                 dim_out=1,
                 layer_num=3,
                 device=device).to(device)

    print(f'The model has {count_parameters(model):,} trainable parameters')
    model.apply(initialize_weights)

    optimizer = optim.Adam(model.parameters(), lr=p_lr)

    features1_train = np.concatenate((xc1_train, z1_train), axis=1)
    features0_train = np.concatenate((xc0_train, z0_train), axis=1)
    features1_val = np.concatenate((xc1_val, z1_val), axis=1)
    features0_val = np.concatenate((xc0_val, z0_val), axis=1)

    or_train_dataset = SelectionDataset(np.concatenate((features1_train, features0_train), axis=0),
                                        np.concatenate((w1_train, w0_train), axis=0),
                                        np.concatenate((np.ones((w1_train.shape[0], 1)),
                                                        np.zeros((w0_train.shape[0], 1))), axis=0))
    train_loader = DataLoader(or_train_dataset, batch_size=p_batch_size, shuffle=True)

    or_val_dataset = SelectionDataset(np.concatenate((features1_val, features0_val), axis=0),
                                      np.concatenate((w1_val, w0_val), axis=0),
                                      np.concatenate((np.ones((w1_val.shape[0], 1)),
                                                      np.zeros((w0_val.shape[0], 1))), axis=0))
    val_loader = DataLoader(or_val_dataset, batch_size=p_batch_size, shuffle=True)

    cross_entropy_func = nn.BCELoss()

    best_val_loss = None
    best_loss_list = []

    training_time = 0

    for epoch in range(p_epochs):
        model.train()
        loss_or_sum = 0
        t1 = time.time()
        for batch in train_loader:
            feature, y, odds_label = batch
            feature = feature.to(device)
            y = y.to(device)
            odds_label = odds_label.to(torch.float32).to(device)

            odds_hat = model(feature, y)

            loss_or = cross_entropy_func(odds_hat, odds_label)

            optimizer.zero_grad()
            loss_or.backward()
            optimizer.step()

            loss_or_sum += loss_or

        train_loss = loss_or_sum / len(train_loader)

        t2 = time.time()
        epoch_time = t2 - t1
        training_time += epoch_time

        model.eval()
        loss_or_sum = 0
        with torch.no_grad():
            for index, batch in enumerate(val_loader):
                feature, y, odds_label = batch
                feature = feature.to(device)
                y = y.to(device)
                odds_label = odds_label.to(torch.float32).to(device)

                odds_hat = model(feature, y)

                loss_or = cross_entropy_func(odds_hat, odds_label)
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

    print("Training time of p-net-z: ", training_time)


if __name__ == '__main__':
    run()
