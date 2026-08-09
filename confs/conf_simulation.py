import torch

device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")

# representation learning
dim_xc_rep = 4
dim_sv_rep = 4
weight_kld = 1
weight_q = 1

# mutual information
weight_mi = 0.1
init_lr = 1e-5
hidden_size = 4

# hypothesis test (shadow variable)
q_lr = 0.003
q_epochs = 100
q_batch_size = 256  # large
sv_threshold = 0.05

# training
batch_size = 256
num_workers = 0
lr = 0.001
w_decay = 0.0001
total_epochs = 10
best_list_len = 3

# OR
kernel = 'gaussian'
bandwidth = 'scott'
or_batch_size = 32
or_epochs = 100
or_lr = 1e-7

# P
p_batch_size = 256
p_epochs = 100
p_lr = 0.003

# exp
dataset = 'simulation'
seed = 42  # 42

