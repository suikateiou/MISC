import copy
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset


def get_var_df(df, var):
    return df[var]
    # return df[var_cols].to_numpy()


def cat(data_list, axis=1):
    try:
        output = torch.cat(data_list, axis)
    except:
        output = np.concatenate(data_list, axis)

    return output


def split(data, split_ratio=0.5):
    data1 = copy.deepcopy(data)
    data2 = copy.deepcopy(data)

    split_num = int(data.length * split_ratio)
    data1.split(0, split_num)
    data2.split(split_num, data.length)

    return data1, data2


class NpzFile(object):
    def __init__(self, data_dict):
        self.data = data_dict
        self.files = list(data_dict.keys())

    def __getitem__(self, key):
        return self.data[key]

    def keys(self):
        return self.files


class QDataset(Dataset):
    def __init__(self, x, z, y, delta):
        self.x = x
        self.z = z
        self.y = y
        self.delta = delta

    def __getitem__(self, item):
        return self.x[item], self.z[item], self.y[item], self.delta[item]

    def __len__(self):
        return len(self.delta)


class SelectionDataset(Dataset):
    def __init__(self, x, y, delta):
        self.x = x
        self.y = y
        self.delta = delta

    def __getitem__(self, item):
        return self.x[item], self.y[item], self.delta[item]

    def __len__(self):
        return len(self.delta)


class CausalDataset(object):
    def __init__(self, dataset, filename, disentangle=True, test=False):
        self.dataset = dataset
        self.disentangle = disentangle
        self.test = test
        self.data_path = '/data/home/wangyingrong/MISC/data/%s/%s' % (dataset, filename)

        self.raw_data = np.load(self.data_path)
        if self.disentangle:
            self.dim_feature = self.raw_data['xc'].shape[-1]
            self.dim_shadow = self.raw_data['z'].shape[-1]
        else:
            self.dim_feature = self.raw_data['x'].shape[-1]
            self.dim_shadow = 0
        self.dim_treatment = 1
        self.dim_outcome = 1

        self.data = getDataset(self.raw_data, self.disentangle)

    def get_data(self):
        return self.data

    def tensor(self):
        self.data.tensor()

    def double(self):
        self.data.double()

    def float(self):
        self.data.float()

    def detach(self):
        self.data.detach()

    def to(self, device='cpu'):
        self.data.to(device)

    def cpu(self):
        self.data.cpu()

    def numpy(self):
        self.data.numpy()

    def __len__(self):
        return self.data.length

    def __getitem__(self, index):
        w = self.data[index]['w']
        y = self.data[index]['y']
        delta = self.data[index]['delta']

        w = torch.from_numpy(w.astype('float32'))
        y = torch.from_numpy(y.astype('float32'))
        delta = torch.from_numpy(delta.astype('float32'))

        if self.disentangle:
            xc = self.data[index]['xc']
            xc = torch.from_numpy(xc.astype('float32'))
            z = self.data[index]['z']
            z = torch.from_numpy(z.astype('float32'))
            if self.test:
                cate = self.data[index]['cate']
                cate = torch.from_numpy(cate.astype('float32'))
                return xc, cate
            else:
                return xc, z, w, y, delta
        else:
            x = self.data[index]['x']
            x = torch.from_numpy(x.astype('float32'))
            return x, w, y, delta


class getDataset(Dataset):
    def __init__(self, array, disentangle=True):
        if disentangle:
            self.length = array['xc'].shape[0]
        else:
            self.length = array['x'].shape[0]
        self.Vars = array.files

        for var in self.Vars:
            exec(f'self.{var}=get_var_df(array, \'{var}\')')

    def split(self, start, end):
        for var in self.Vars:
            try:
                exec(f'self.{var} = self.{var}[start:end]')
            except:
                pass

        self.length = end - start

    def cpu(self):
        for var in self.Vars:
            try:
                exec(f'self.{var} = self.{var}.cpu()')
            except:
                break

    def cuda(self, n=0):
        for var in self.Vars:
            try:
                exec(f'self.{var} = self.{var}.cuda({n})')
            except:
                break

    def to(self, device='cpu'):
        for var in self.Vars:
            try:
                exec(f'self.{var} = self.{var}.to(\'{device}\')')
            except:
                break

    def tensor(self):
        for var in self.Vars:
            try:
                exec(f'self.{var} = torch.Tensor(self.{var})')
            except:
                break

    def float(self):
        for var in self.Vars:
            try:
                exec(f'self.{var} = torch.Tensor(self.{var}).float()')
            except:
                break

    def double(self):
        for var in self.Vars:
            try:
                exec(f'self.{var} = torch.Tensor(self.{var}).double()')
            except:
                break

    def detach(self):
        for var in self.Vars:
            try:
                exec(f'self.{var} = self.{var}.detach()')
            except:
                break

    def numpy(self):
        try:
            self.detach()
        except:
            pass

        try:
            self.cpu()
        except:
            pass

        for var in self.Vars:
            try:
                exec(f'self.{var} = self.{var}.numpy()')
            except:
                break

    def pandas(self, path=None):
        var_list = []
        var_dims = []
        var_name = []
        for var in self.Vars:
            exec(f'var_list.append(self.{var})')
            exec(f'var_dims.append(self.{var}.shape[1])')
        for i in range(len(self.Vars)):
            for d in range(var_dims[i]):
                var_name.append(self.Vars[i] + str(d))
        df = pd.DataFrame(np.concatenate(var_list, axis=1), columns=var_name)

        if path is not None:
            df.to_csv(path, index=False)
        return df

    def __getitem__(self, idx):
        var_dict = {}
        for var in self.Vars:
            exec(f'var_dict[\'{var}\']=self.{var}[idx]')

        return var_dict

    def __len__(self):
        return self.length
