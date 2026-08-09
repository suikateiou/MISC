import time

import torch
import torch.nn as nn
from util.data_loader import QDataset
from torch.utils.data import DataLoader


class QFunc(nn.Module):
    def __init__(self, dim_in, dim_out):
        super(QFunc, self).__init__()
        self.output_label_layer = nn.Sigmoid()
        self.output_layer = nn.Linear(dim_in, dim_out)

    def forward(self, x):
        x_rep = x.to(torch.float32)
        label = self.output_label_layer(self.output_layer(x_rep))
        return label


class ShadowVariableSelector(nn.Module):
    def __init__(self, dim_rep_xc, dim_rep_sv, device, q_lr, q_epochs, q_batch_size, sv_threshold):
        super(ShadowVariableSelector, self).__init__()

        self.device = device
        self.lr = q_lr
        self.epochs = q_epochs
        self.bs = q_batch_size
        self.sv_threshold = sv_threshold
        self.dim_rep_sv = dim_rep_sv

        self.q_model = QFunc(dim_in=dim_rep_xc+1, dim_out=1).to(self.device)
        self.opt_q = torch.optim.Adam(self.q_model.parameters(), lr=self.lr)

    def check_independence(self, x_train, z_train, y_train, delta_train, x_val, z_val, y_val, delta_val):
        q_train_dataset = QDataset(x_train, z_train, y_train, delta_train)
        q_train_dataloader = DataLoader(q_train_dataset, batch_size=self.bs, shuffle=True)
        q_val_dataset = QDataset(x_val, z_val, y_val, delta_val)
        q_val_dataloader = DataLoader(q_val_dataset, batch_size=self.bs, shuffle=True)

        flag_pass = False

        training_time = 0

        for e in range(self.epochs):
            self.q_model.train()
            loss_q_sum = 0
            t1 = time.time()
            for batch in q_train_dataloader:
                x_all, z_all, y_all, delta_all = batch
                x_all = x_all.to(self.device)
                z_all = z_all.to(self.device)
                y_all = y_all.to(self.device)
                delta_all = torch.squeeze(delta_all).to(self.device)

                x = x_all[delta_all == 1]
                x_us = x_all[delta_all == 0]
                z = z_all[delta_all == 1]
                z_us = z_all[delta_all == 0]
                y = y_all[delta_all == 1]

                if y.shape[0] > 0:
                    q_input = torch.cat((x, y), dim=1)
                    q_hat = self.q_model(q_input)
                    loss_q = torch.mean((1 / (q_hat + 1e-4) - 1) * torch.cat((x, z), 1)) - torch.mean(
                        torch.cat((x_us, z_us), 1))

                else:
                    loss_q = - torch.mean(torch.cat((x_us, z_us), 1))

                loss_q = torch.sqrt(loss_q * loss_q)

                self.opt_q.zero_grad()
                loss_q.backward()
                self.opt_q.step()
                loss_q_sum += loss_q
                # print("training loss q: ", loss_q_sum)

            train_loss = loss_q_sum / len(q_train_dataloader)

            t2 = time.time()
            epoch_time = t2 - t1
            training_time += epoch_time

            self.q_model.eval()
            loss_q_sum = 0

            with torch.no_grad():
                for index, batch in enumerate(q_val_dataloader):
                    x_all, z_all, y_all, delta_all = batch
                    x_all = x_all.to(self.device)
                    z_all = z_all.to(self.device)
                    y_all = y_all.to(self.device)
                    delta_all = torch.squeeze(delta_all).to(self.device)

                    x = x_all[delta_all == 1]
                    z = z_all[delta_all == 1]
                    z_us = z_all[delta_all == 0]
                    x_us = x_all[delta_all == 0]
                    y = y_all[delta_all == 1]
                    if y.shape[0] > 0:
                        q_input = torch.cat((x, y), dim=1)

                        q_hat = self.q_model(q_input)
                        loss_q = torch.mean((1 / (q_hat + 1e-4) - 1) * torch.cat((x, z), 1)) - torch.mean(
                            torch.cat((x_us, z_us), 1))

                    else:
                        loss_q = - torch.mean(torch.cat((x_us, z_us), 1))

                    loss_q = torch.sqrt(loss_q * loss_q)

                    loss_q_sum += loss_q


            val_loss = loss_q_sum / len(q_val_dataloader)

            print("Epoch %d | Train loss: %.4f | Val loss: %.4f" % (e+1, train_loss, val_loss))

            if val_loss <= self.sv_threshold:
                flag_pass = True
                break

        return flag_pass, training_time

    def forward(self, x_train, z_train, y_train, delta_train, x_val, z_val, y_val, delta_val):
        index_list = []
        training_time = 0
        for i in range(self.dim_rep_sv):
            print("Checking the %d-th dimension" % i)
            z_train_curr = z_train[:, i].reshape(-1, 1)
            z_val_curr = z_val[:, i].reshape(-1, 1)
            flag, curr_time = self.check_independence(x_train, z_train_curr, y_train, delta_train, x_val, z_val_curr, y_val,
                                           delta_val)
            training_time += curr_time
            if flag:
                index_list.append(i)
                print("The %d-th dimension passed!" % i)

        print("Overall training time for hypothesis testsing is: ", training_time)

        return index_list

