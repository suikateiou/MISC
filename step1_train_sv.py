import os
import random
import time

import numpy as np
from confs.conf_simulation import *

from torch import nn, optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from util.data_loader import CausalDataset
from src.VAE.vanilla_vae import VanillaVAE
from src.MutualInfor.disentangle_net import DisentangleNet
from src.MISC.sv_selector import QFunc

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


def run(best_loss, initialize):
    set_seed(seed)

    seed_folder = 'saved/%s/disentangle/seed_%d' % (dataset, seed)
    if not os.path.exists(seed_folder):
        os.mkdir(seed_folder)

    train_data_path = 's1_raw/all_train.npz'
    trainset = CausalDataset(dataset, train_data_path, disentangle=False)
    train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=num_workers)

    val_data_path = 's1_raw/all_validation.npz'
    valset = CausalDataset(dataset, val_data_path, disentangle=False)
    val_loader = DataLoader(valset, batch_size=batch_size, shuffle=True, num_workers=num_workers)

    model = VanillaVAE(dim_x=trainset.dim_feature,
                       dim_z=dim_xc_rep+dim_sv_rep).to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=w_decay)

    print(f'The model has {count_parameters(model):,} trainable parameters')
    if initialize:
        model.apply(initialize_weights)
        best_loss_list = []
    else:
        ckpt_path = 'saved/%s/disentangle/seed_%d/model-%.4f.pt' % (
        dataset, seed, best_loss)
        model_ckpt = torch.load(ckpt_path, map_location='cpu')
        model.load_state_dict(model_ckpt['model'])
        optimizer.load_state_dict(model_ckpt['optimizer'])
        best_loss_list = [best_loss]

    mi_estimator = DisentangleNet(dim_x=dim_xc_rep,
                                  dim_z=dim_sv_rep,
                                  dim_w=trainset.dim_treatment,
                                  dim_y=trainset.dim_outcome,
                                  hidden_size=hidden_size,
                                  device=device).to(device)

    mi_optimizer = torch.optim.Adam(mi_estimator.parameters(), lr=init_lr)

    q_model = QFunc(dim_in=dim_xc_rep+1, dim_out=1).to(device)
    q_optimizer = torch.optim.Adam(q_model.parameters(), lr=q_lr)

    training_time = 0

    for epoch in range(total_epochs):
        epoch_loss = 0
        t1 = time.time()
        for i, batch in enumerate(train_loader):

            x, w, y, delta = batch
            x = x.to(device)
            w = w.to(device)
            y = y.to(device)

            for j in range(5):
                model.eval()
                mi_estimator.train()
                q_model.eval()

                [x_recon, mu, log_var, latent_rep] = model(x)
                xc = latent_rep[:, :dim_xc_rep]
                z = latent_rep[:, dim_xc_rep:]
                loss_lld = mi_estimator.learning_loss(xc, w, z, y).mean()

                mi_optimizer.zero_grad()
                loss_lld.backward()
                mi_optimizer.step()

            for k in range(5):
                model.eval()
                mi_estimator.eval()
                q_model.train()

                [x_recon, mu, log_var, latent_rep] = model(x)
                xc = latent_rep[:, :dim_xc_rep]  # confounder
                z = latent_rep[:, dim_xc_rep:]  # shadow variable

                d1_mask = (delta == 1).any(dim=1)
                xc_d1 = xc[d1_mask]
                z_d1 = z[d1_mask]
                y_d1 = y[d1_mask]

                d0_mask = (delta == 0).any(dim=1)
                xc_d0 = xc[d0_mask]
                z_d0 = z[d0_mask]

                if y_d1.shape[0] > 0:
                    q_inputs = torch.cat((xc_d1, y_d1), dim=1)
                    q_hat = q_model(q_inputs)
                    loss_hypothesis = torch.mean((1 / (q_hat + 1e-4) - 1) * torch.cat((xc_d1, z_d1), 1)) - torch.mean(
                        torch.cat((xc_d0, z_d0), 1))
                else:
                    loss_hypothesis = - torch.mean(torch.cat((xc_d0, z_d0), 1))
                loss_hypothesis = torch.sqrt(loss_hypothesis * loss_hypothesis)

                q_optimizer.zero_grad()
                loss_hypothesis.backward()
                q_optimizer.step()


            model.train()
            mi_estimator.eval()
            q_model.eval()

            [x_recon, mu, log_var, latent_rep] = model(x)
            xc = latent_rep[:, :dim_xc_rep]  # confounder
            z = latent_rep[:, dim_xc_rep:]  # shadow variable

            loss_rec = F.mse_loss(x_recon, x)
            loss_kld = torch.mean(-0.5 * torch.sum(1 + log_var - mu ** 2 - log_var.exp(), dim=1), dim=0)
            loss_mi = mi_estimator(xc, w, z, y).mean()

            d1_mask = (delta == 1).any(dim=1)
            xc_d1 = xc[d1_mask]
            z_d1 = z[d1_mask]
            y_d1 = y[d1_mask]

            d0_mask = (delta == 0).any(dim=1)
            xc_d0 = xc[d0_mask]
            z_d0 = z[d0_mask]

            if y_d1.shape[0] > 0:
                q_inputs = torch.cat((xc_d1, y_d1), dim=1)
                q_hat = q_model(q_inputs)
                loss_q = torch.mean((1 / (q_hat + 1e-4) - 1) * torch.cat((xc_d1, z_d1), 1)) - torch.mean(
                    torch.cat((xc_d0, z_d0), 1))
            else:
                loss_q = - torch.mean(torch.cat((xc_d0, z_d0), 1))
            loss_q = torch.sqrt(loss_q * loss_q)
            loss = loss_rec + loss_kld * weight_kld + weight_mi * loss_mi + loss_q * weight_q

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()



            epoch_loss += loss.item()

        curr_loss = epoch_loss / len(train_loader)

        t2 = time.time()
        epoch_time = t2 - t1
        training_time += epoch_time

        model.eval()
        mi_estimator.eval()
        q_model.eval()
        loss_sum = 0
        with torch.no_grad():
            for index, batch in enumerate(val_loader):
                x, w, y, delta = batch

                x = x.to(device)
                w = w.to(device)
                y = y.to(device)

                [x_recon, mu, log_var, latent_rep] = model(x)
                xc = latent_rep[:, :dim_xc_rep]  # confounder
                z = latent_rep[:, dim_xc_rep:]  # shadow variable

                loss_rec = F.mse_loss(x_recon, x)
                loss_kld = torch.mean(-0.5 * torch.sum(1 + log_var - mu ** 2 - log_var.exp(), dim=1), dim=0)
                loss_mi = mi_estimator(xc, w, z, y).mean()

                d1_mask = (delta == 1).any(dim=1)
                xc_d1 = xc[d1_mask]
                z_d1 = z[d1_mask]
                y_d1 = y[d1_mask]

                d0_mask = (delta == 0).any(dim=1)
                xc_d0 = xc[d0_mask]
                z_d0 = z[d0_mask]

                if y_d1.shape[0] > 0:
                    q_inputs = torch.cat((xc_d1, y_d1), dim=1)
                    q_hat = q_model(q_inputs)
                    loss_q = torch.mean((1 / (q_hat + 1e-4) - 1) * torch.cat((xc_d1, z_d1), 1)) - torch.mean(
                        torch.cat((xc_d0, z_d0), 1))
                else:
                    loss_q = - torch.mean(torch.cat((xc_d0, z_d0), 1))
                loss_q = torch.sqrt(loss_q * loss_q)
                loss = loss_rec + loss_kld * weight_kld + weight_mi * loss_mi + loss_q * weight_q
                

                loss_sum += loss

            val_loss = loss_sum / len(val_loader)

            print(f'Epoch: {epoch + 1} | Train Loss: {curr_loss:.4f} | Val Loss: {val_loss:.4f}')

            if best_loss > val_loss > -2:
                best_loss = val_loss

                ckpt = {
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict()
                }
                filename = 'model-%.4f.pt' % best_loss
                torch.save(ckpt, seed_folder + '/' + filename)

                best_loss_list.append(val_loss.item())

                if len(best_loss_list) > best_list_len:
                    del_loss = best_loss_list.pop(0)
                    del_path = 'saved/%s/disentangle/seed_%d/model-%.4f.pt' % (
                    dataset, seed, del_loss)
                    if os.path.isfile(del_path):
                        os.remove(del_path)
                    else:
                        print(f"File does not exist：{del_path}")

    print("Training time for %d epochs: %f" % (total_epochs, training_time))


if __name__ == '__main__':
    run(best_loss=999999, initialize=True)
