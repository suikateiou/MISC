import numpy as np

dst_dir = 'data/simulation/s1_raw/'


dim_x = 5
x_uniform = (0, 1)
informative_strength = 1
shadow_strength = 1


def cal_lam_t(x, w, noise=None):
    x1 = x[:, 1].reshape(-1, 1)
    x2 = x[:, 2].reshape(-1, 1)
    x3 = x[:, 3].reshape(-1, 1)
    if noise is None:
        lam_t = -1.85 - shadow_strength * 0.8 * (x1 < 0.5) + shadow_strength * 0.7 * np.sqrt(x2) + 0.2 * x3 + \
            (0.7 - shadow_strength * 0.4 * (x1 < 0.5) - shadow_strength * 0.4 * np.sqrt(x2)) * w + np.random.randn(len(x), 1)
    else:
        lam_t = -1.85 - shadow_strength * 0.8 * (x1 < 0.5) + shadow_strength * 0.7 * np.sqrt(x2) + 0.2 * x3 + \
                (0.7 - shadow_strength * 0.4 * (x1 < 0.5) - shadow_strength * 0.4 * np.sqrt(x2)) * w + noise
    return lam_t


def cal_lam_c(x, w, t):
    x3 = x[:, 3].reshape(-1, 1)
    x4 = x[:, 1].reshape(-1, 1)
    x0 = x[:, 2].reshape(-1, 1)
    lam_c = -1.75 - 0.5 * np.sqrt(x3) + 0.2 * x4 + w * (1.15 + 0.5 * (x0 < 0.5) - 0.3 * np.sqrt(x3)) + informative_strength * t
    return lam_c


def cal_p(x):
    w = np.array(
        [0.2] * 3 + [-0.2] * 2
    ).reshape((x.shape[1], 1))
    b = np.random.randn(len(x), 1)
    gen_res = np.dot(x, w) + b
    p = 1 / (1 + np.exp(-gen_res))
    return p


def process_dataset(dataset, n_samples):
    data_x = np.random.uniform(x_uniform[0], x_uniform[1], size=(n_samples, dim_x))
    data_w = np.random.binomial(n=1, p=cal_p(data_x), size=(n_samples, 1))

    lam_t = cal_lam_t(data_x, data_w)
    data_t = np.exp(lam_t)
    lam_c = cal_lam_c(data_x, data_w, data_t)
    data_c = np.sqrt(-np.log(np.random.uniform(0, 1, (len(data_w), 1))) / np.exp(lam_c))
    data_y = np.minimum(data_t, data_c)
    delta = (data_t <= data_c).astype(int)
    censoring_rate = (delta == 0).mean()

    d1_indices = delta == 1
    d1_indices = d1_indices.flatten()
    data_dict_d1 = {
        'x': data_x[d1_indices],
        'w': data_w[d1_indices],
        'y': data_y[d1_indices],
        'delta': delta[d1_indices]
    }
    dst_path1 = dst_dir + 'delta1_%s.npz' % dataset
    np.savez(dst_path1, **data_dict_d1)

    d0_indices = delta == 0
    d0_indices = d0_indices.flatten()
    data_dict_d0 = {
        'x': data_x[d0_indices],
        'w': data_w[d0_indices],
        'y': data_y[d0_indices],
        'delta': delta[d0_indices]
    }
    dst_path0 = dst_dir + 'delta0_%s.npz' % dataset
    np.savez(dst_path0, **data_dict_d0)

    print("Lam_t: ", np.min(lam_t), np.max(lam_t), np.mean(lam_t))
    print("T: ", np.min(data_t), np.max(data_t), np.mean(data_t))
    print("C: ", np.min(data_c), np.max(data_c), np.mean(data_c))
    print("Y: ", np.min(data_y), np.max(data_y), np.mean(data_y))
    print("Censoring rate: ", censoring_rate, n_samples, data_dict_d1['w'].shape[0], data_dict_d0['w'].shape[0])
    print("Shape: ", data_x.shape, data_w.shape, data_y.shape, delta.shape)
    print("=" * 50)


def process_cf_dataset(n_samples):
    data_x = np.random.uniform(x_uniform[0], x_uniform[1], size=(n_samples, dim_x))

    noise = np.random.randn(n_samples, 1)

    data_w0 = np.zeros((n_samples, 1))
    lam_t0 = cal_lam_t(data_x, data_w0, noise)
    data_t0 = np.exp(lam_t0)

    data_w1 = np.ones((n_samples, 1))
    lam_t1 = cal_lam_t(data_x, data_w1, noise)
    data_t1 = np.exp(lam_t1)

    cate = data_t1 - data_t0

    print("CATE: ", np.min(cate), np.max(cate), np.mean(cate))
    print("Shape: ", data_x.shape, cate.shape)
    print("=" * 50)

    data_dict = {
        'x': data_x,
        'cate': cate
    }
    dst_path = dst_dir + 'test.npz'
    np.savez(dst_path, **data_dict)


if __name__ == '__main__':
    process_dataset(dataset='train', n_samples=5000)
    process_dataset(dataset='validation', n_samples=2000)
    process_cf_dataset(n_samples=5000)
