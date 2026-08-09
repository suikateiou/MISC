import numpy as np
import pandas as pd
import torch
import os
import random
import torch.optim as optim
from sklearn.metrics import mean_squared_error

from src.DCSurvival.survival import DCSurvival, MixExpPhi


def set_seed(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"Random seed set to: {seed}")


def run_copula(train_data, test_data, dataset_name='simulation'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def to_tensor(data_dict, test=False):
        x = torch.from_numpy(data_dict['x']).float().to(device)
        if test:
            return x

        y = torch.from_numpy(data_dict['y']).float().to(device)
        d = torch.from_numpy(data_dict['delta']).float().to(device) if 'delta' in data_dict else torch.ones_like(y)
        return x, y, d

    x_train, y_train, d_train = to_tensor(train_data)
    x_test = to_tensor(test_data, test=True)

    phi = MixExpPhi().to(device)
    model = DCSurvival(phi=phi, device=device, num_features=x_train.shape[1], tol=1e-8).to(device)

    model.eval()
    with torch.no_grad():
        def get_expected_survival_time(X):
            batch_size = X.shape[0]
            t_max = y_train.max().item()
            t_steps = torch.linspace(0, t_max, 50).to(device)

            surv_probs = []
            for t in t_steps:
                t_input = torch.full((batch_size,), t.item(), device=device)
                s = model.survival(X=X, t=t_input)
                surv_probs.append(s)

            surv_probs = torch.stack(surv_probs)
            expected_t = torch.trapz(surv_probs, t_steps, dim=0)
            return expected_t

        predicted_ite = get_expected_survival_time(x_test).cpu().numpy()

    print(f"\n--- {dataset_name.upper()} Evaluation ---")

    if dataset_name == 'actg':
        test_w_np = test_data['w'].flatten()
        test_y_np = test_data['y'].flatten()

        mask1 = (test_w_np == 1)
        mask0 = (test_w_np == 0)

        real_diff = test_y_np[mask1].mean() - test_y_np[mask0].mean()

        y1_hat = predicted_ite[mask1]
        y0_hat = predicted_ite[mask0]

        est_diff = y1_hat.mean() - y0_hat.mean()

        abs_error = abs(real_diff - est_diff)
        bias = real_diff - est_diff

        print(f"Real Observed Diff (Group Mean): {real_diff:.6f}")
        print(f"Estimated Diff (Model Pred):    {est_diff:.6f}")
        print(f"MAE (Abs Error):                {abs_error:.6f}")
        print(f"Bias:                           {bias:.6f}")

        if 'y1' in test_data and 'y0' in test_data:
            gt_ate = np.mean(test_data['y1'] - test_data['y0'])
            print(f"Ground Truth ATE:               {gt_ate:.6f}")
            print(f"True ATE Bias:                  {est_diff - gt_ate:.6f}")

    else:
        if 'cate' in test_data:
            gt_cate = test_data['cate']
            pehe = np.sqrt(mean_squared_error(gt_cate, predicted_ite))
            print(f"PEHE: {pehe:.6f}")
        else:
            print(f"Estimated ATE (Mean of Pred): {np.mean(predicted_ite):.6f}")

    return predicted_ite


def load_data(dataset):
    base_path = 'data/%s/s1_raw/' % dataset
    train_data = np.load(base_path + 'all_train.npz')
    test_data = np.load(base_path + 'test.npz')
    return train_data, test_data


if __name__ == "__main__":
    torch.set_default_tensor_type(torch.FloatTensor)

    set_seed(seed=42)

    dataset = 'simulation'
    train_d, test_d = load_data(dataset)
    run_copula(train_d, test_d, dataset)
