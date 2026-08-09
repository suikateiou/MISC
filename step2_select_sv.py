import time

import numpy as np
from confs.conf_simulation import *

from util.data_loader import CausalDataset
from src.VAE.vanilla_vae import VanillaVAE
from src.MISC.sv_selector import ShadowVariableSelector
import random
import os


def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def disentangle(ckpt_file, filename):
    data_path = 's1_raw/' + filename
    data_set = CausalDataset(dataset, data_path, disentangle=False)

    model = VanillaVAE(dim_x=data_set.dim_feature,
                       dim_z=dim_xc_rep + dim_sv_rep).to(device)

    ckpt_path = 'saved/%s/disentangle/seed_%d/%s' % (dataset, seed, ckpt_file)

    model_ckpt = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(model_ckpt['model'])

    inputs = torch.from_numpy(data_set.raw_data['x'].astype('float32')).to(device)
    model.eval()
    outputs = model(inputs)[-1].cpu().detach().numpy()
    xc = outputs[:, :dim_xc_rep]
    sv = outputs[:, dim_xc_rep:]

    if filename == 'test.npz' and dataset != 'actg':
        data_dict = {
            'xc': xc,
            'z': sv,
            'cate': data_set.raw_data['cate']
        }
    else:
        data_dict = {
            'xc': xc,
            'z': sv,
            'w': data_set.raw_data['w'],
            'y': data_set.raw_data['y'],
            'delta': data_set.raw_data['delta']
        }
    file_path = 'data/%s/s2_disentangle/%s' % (dataset, filename)
    np.savez(file_path, **data_dict)


def process_shadow_variable():
    data_path_d0_train = 's2_disentangle/delta0_train.npz'
    data_d0_train = CausalDataset(dataset, data_path_d0_train, disentangle=True).raw_data
    data_path_d1_train = 's2_disentangle/delta1_train.npz'
    data_d1_train = CausalDataset(dataset, data_path_d1_train, disentangle=True).raw_data
    xc_train = np.concatenate((data_d0_train['xc'], data_d1_train['xc']), axis=0)
    z_train = np.concatenate((data_d0_train['z'], data_d1_train['z']), axis=0)
    y_train = np.concatenate((data_d0_train['y'], data_d1_train['y']), axis=0)
    delta_train = np.concatenate((data_d0_train['delta'], data_d1_train['delta']), axis=0)

    data_path_d0_val = 's2_disentangle/delta0_validation.npz'
    data_d0_val = CausalDataset(dataset, data_path_d0_val, disentangle=True).raw_data
    data_path_d1_val = 's2_disentangle/delta1_validation.npz'
    data_d1_val = CausalDataset(dataset, data_path_d1_val, disentangle=True).raw_data
    xc_val = np.concatenate((data_d0_val['xc'], data_d1_val['xc']), axis=0)
    z_val = np.concatenate((data_d0_val['z'], data_d1_val['z']), axis=0)
    y_val = np.concatenate((data_d0_val['y'], data_d1_val['y']), axis=0)
    delta_val = np.concatenate((data_d0_val['delta'], data_d1_val['delta']), axis=0)

    sv_test = ShadowVariableSelector(dim_rep_xc=dim_xc_rep,
                                     dim_rep_sv=dim_sv_rep,
                                     device=device,
                                     q_lr=q_lr,
                                     q_epochs=q_epochs,
                                     q_batch_size=q_batch_size,
                                     sv_threshold=sv_threshold).to(device)

    sv_index_list = sv_test(xc_train, z_train, y_train, delta_train, xc_val, z_val, y_val, delta_val)

    print("Shadow variable has %d dimensions after testing" % len(sv_index_list))

    return sv_index_list


def choose_shadow_variable(sv_index_list, filename):
    src_path = 'data/%s/s2_disentangle/%s' % (dataset, filename)
    dst_path = 'data/%s/s3_shadow/%s' % (dataset, filename)

    data = np.load(src_path)


    if filename == 'test.npz' and dataset != 'actg':
        new_data = {
            'xc': data['xc'],
            'z': data['z'][:, sv_index_list],
            'cate': data['cate']
        }
        print(new_data['xc'].shape, new_data['z'].shape, new_data['cate'].shape)
    else:
        new_data = {
            'xc': data['xc'],
            'z': data['z'][:, sv_index_list],
            'w': data['w'],
            'y': data['y'],
            'delta': data['delta']
        }
        print(new_data['xc'].shape, new_data['z'].shape, new_data['w'].shape, new_data['y'].shape, new_data['delta'].shape)
    np.savez(dst_path, **new_data)


if __name__ == '__main__':
    set_seed(seed)

    file_list = ['delta0_train.npz', 'delta0_validation.npz', 'delta1_train.npz', 'delta1_validation.npz', 'test.npz']
    for file in file_list:
        disentangle(ckpt_file='model-xxx.pt', filename=file)

    t1 = time.time()
    sv_index_list = process_shadow_variable()
    t2 = time.time()
    print("Further selection time: ", t2-t1)

    for file in file_list:
        choose_shadow_variable(sv_index_list, file)
