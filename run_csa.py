import os
import argparse
import random
import torch
import torch.optim as optim
import logging
import time

import numpy as np

from src.CSA.csa import CSA
from src.CSA.encoder import Encoder
from src.CSA.decoder_normal import DecoderNormal
from src.CSA.decoder_weibull import DecoderWeibull
from src.CSA.decoder_non_param import DecoderNonParam
from src.CSA.utils import helpers, train_eval
from src.CSA.utils.custom_batch import build_iterator
from src.CSA.utils.metrics import plot_cost
from src.CSA.utils.cost import l1_loss, l2_loss
from confs.conf_simulation import *


def init_config():
    parser = argparse.ArgumentParser(description='Causal Survival Analysis')
    parser.add_argument('--epochs', type=int, default='20', help='epochs')
    parser.add_argument('--GPUID', type=str, default='0', help='GPU ID')
    parser.add_argument('--config_num', type=int, default='0', help='use config line number')
    parser.add_argument('--alpha', type=float, default='0.1', help='IPM weight')
    parser.add_argument('--batch_size', default='64', type=int)
    parser.add_argument('--hidden_dim', default='64', type=int)
    parser.add_argument('--beta1', default='0.9', type=float)
    parser.add_argument('--beta2', default='0.999', type=float)
    parser.add_argument('--dropout', default='0.2', type=float)
    parser.add_argument('--l1_reg', default='0.001', type=float)
    parser.add_argument('--l2_reg', default='0.001', type=float)
    parser.add_argument('--learning_rate', default='3e-3', type=float)
    parser.add_argument('--require_improvement', default='10000', type=int)
    parser.add_argument('--sample_size', default='1000', type=int)
    parser.add_argument('--method', default='CSA', type=str, help='select from {SR, CSA, CSA-INFO, AFT, AFT-Weibull}')

    args = parser.parse_args()

    if not os.path.isdir('saved/%s/csa/matrix' % dataset):
        os.makedirs('saved/%s/csa/matrix' % dataset)
    if not os.path.isdir('saved/%s/csa/plots' % dataset):
        os.makedirs('saved/%s/csa/plots' % dataset)
    if not os.path.isdir('saved/{}/csa/matrix/run_{}_alpha_{}'.format(dataset, args.config_num, args.alpha)):
        os.makedirs('saved/{}/csa/matrix/run_{}_alpha_{}'.format(dataset, args.config_num, args.alpha))
    if not os.path.isdir('saved/{}/csa/plots/run_{}_alpha_{}'.format(dataset, args.config_num, args.alpha)):
        os.makedirs('saved/{}/csa/plots/run_{}_alpha_{}'.format(dataset, args.config_num, args.alpha))
    if not os.path.isdir('saved/%s/csa/logs' % dataset):
        os.makedirs('saved/%s/csa/logs' % dataset)
    if not os.path.isdir('saved/%s/csa/results' % dataset):
        os.makedirs('saved/%s/csa/results' % dataset)

    args.is_non_param = True
    args.is_stochastic = True
    args.is_normal = False

    if args.method == 'SR':
        args.is_stochastic = False

    if 'AFT' in args.method:
        args.is_non_param = False

    if args.method == 'AFT':
        args.is_normal = True

    return args


def run():
    args = init_config()
    GPUID = args.GPUID
    os.environ['CUDA_VISIBLE_DEVICES'] = str(GPUID)
    log_file = 'saved/{}/csa/logs/model_{}_alpha_{}.log'.format(dataset, args.config_num, args.alpha)
    logging.basicConfig(filename=log_file, filemode='w', level=logging.DEBUG)

    train_data_path = 'data/%s/s1_raw/all_train.npz' % dataset
    train_data = np.load(train_data_path)
    valid_data_path = 'data/%s/s1_raw/all_validation.npz' % dataset
    valid_data = np.load(valid_data_path)
    test_data_path = 'data/%s/s1_raw/test.npz' % dataset
    test_data = np.load(test_data_path)

    MODEL_NAME = 'saved/{}/csa/results/CSA_{}.pt'.format(dataset, args.config_num)

    cuda_device = torch.device('cuda')
    cpu_device = torch.device('cpu')
    cuda_tensor = 'torch.cuda.DoubleTensor'
    cpu_tensor = 'torch.DoubleTensor'
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        device = cuda_device
        torch.set_default_tensor_type(cuda_tensor)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.set_default_tensor_type(cpu_tensor)
        device = cpu_device

    model_init = helpers.uniform_initializer(0.01)
    enc = Encoder(input_dim=train_data['x'].shape[1], hidden_dim=args.hidden_dim,
                  dropout=args.dropout, model_init=model_init)

    args.n_components = 0
    dec = None
    if args.method == 'SR':
        dec = DecoderNonParam(output_dim=1, hidden_dim=args.hidden_dim,
                              dropout=args.dropout, model_init=model_init, is_stochastic=args.is_stochastic)
    elif 'CSA' in args.method:
        dec = DecoderNonParam(output_dim=1, hidden_dim=args.hidden_dim,
                              dropout=args.dropout, model_init=model_init, is_stochastic=args.is_stochastic)
    elif args.method == 'AFT':
        dec = DecoderNormal(output_dim=1, hidden_dim=args.hidden_dim,
                            dropout=args.dropout, model_init=model_init)
    elif 'AFT-Weibull' in args.method:
        dec = DecoderWeibull(output_dim=1, hidden_dim=args.hidden_dim,
                             dropout=args.dropout, model_init=model_init)

    else:
        print("choose method")
        exit(1)

    print(args)
    logging.debug(args)

    model = CSA(encoder=enc, decoder=dec).to(device=device)
    print(model)
    logging.debug(model)
    parameters = helpers.count_parameters(model)
    # assert (parameters == N)
    print_param = "The model has trainable parameters:{}".format(parameters)
    print(print_param)
    logging.debug(print_param)

    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, betas=(args.beta1, args.beta2))

    iterators = build_iterator(args=args, train_data=train_data, valid_data=valid_data, test_data=test_data)

    best_ipm = float('inf')
    best_ci = 0.0
    best_epoch = 0
    all_train_loss, all_valid_loss = [], []
    all_train_ci, all_valid_ci = [], []
    all_train_t_reg, all_valid_t_reg = [], []
    all_train_ipm, all_valid_ipm = [], []

    for epoch in range(args.epochs):
        start_time = time.time()

        train_loss, train_t_reg, train_ipm, train_ci = train_eval.train(model=model,
                                                                        iterator=iterators["train_iterator"],
                                                                        optimizer=optimizer, args=args)
        if use_cuda:
            print("MEM USAGE: ", torch.cuda.memory_allocated(device=0))

        valid_loss, valid_t_reg, valid_ipm, valid_ci = train_eval.evaluate(model=model,
                                                                           iterator=iterators[
                                                                               "valid_iterator"], args=args)

        all_train_ipm.append(train_ipm)
        all_valid_ipm.append(valid_ipm)

        all_train_t_reg.append(train_t_reg)
        all_valid_t_reg.append(valid_t_reg)

        all_train_loss.append(train_loss)
        all_valid_loss.append(valid_loss)

        all_train_ci.append(train_ci)
        all_valid_ci.append(valid_ci)

        end_time = time.time()

        epoch_mins, epoch_sec = train_eval.epoch_time(start_time=start_time, end_time=end_time)

        print("valid_ipm: ", valid_ipm, "best_ipm: ", best_ipm, "valid_ci: ", valid_ci, "best_ci: ",
              best_ci)
        improved_str = ''
        ipm_warm_start = args.epochs * 0.2
        if args.alpha > 0 and valid_ipm <= best_ipm and epoch > ipm_warm_start:
            best_ipm = valid_ipm
            best_epoch = epoch
            best_ci = valid_ci
            torch.save(model.state_dict(), MODEL_NAME)
            improved_str = '*'

        elif args.alpha == 0 and valid_ci >= best_ci:
            best_epoch = epoch
            best_ci = valid_ci
            torch.save(model.state_dict(), MODEL_NAME)
            improved_str = '*'

        print_epoch = "Epoch:{} | Time: {}m {}s".format(epoch + 1, epoch_mins, epoch_sec)
        print(print_epoch)
        logging.debug(print_epoch)

        print_train = "\t Train Loss:{} |  t_reg:{} |  ipm:{} |ci:{}".format(train_loss, train_t_reg, train_ipm,
                                                                             train_ci)
        print(print_train)
        logging.debug(print_train)
        print_val = "\t Val Loss: {} | t_reg: {}| ipm:{} | ci:{} | {}".format(valid_loss, valid_t_reg,
                                                                              valid_ipm, valid_ci, improved_str)
        print(print_val)
        logging.debug(print_val)
        print_reg = "Regularization l1 loss:{} | l2 loss:{}".format(l1_loss(scale=args.l1_reg, model=model),
                                                                    l2_loss(scale=args.l2_reg, model=model))
        print(print_reg)
        logging.debug(print_reg)

        if args.n_components > 0:
            var_one = np.exp(dec.one_log_var_set.cpu().detach().numpy())
            print_var_one = "\t Component Variances One: {}".format(var_one)
            print(print_var_one)
            logging.debug(print_var_one)

            var_zero = np.exp(dec.zero_log_var_set.cpu().detach().numpy())
            print_var_zero = "\t Component Variances Zero: {}".format(var_zero)
            logging.debug(print_var_zero)

    print("\t Training Complete, Loading Saved Model !!!")
    logging.debug("\t Training Complete, Loading Saved Model !!!")

    model.load_state_dict(torch.load(MODEL_NAME))
    train_loss, train_t_reg, train_ipm, train_ci = train_eval.evaluate(model=model,
                                                                       iterator=iterators["train_iterator"],
                                                                       args=args)

    print_train = "\t Train Loss:{} |  t_reg:{} | ipm:{} | ci:{}".format(train_loss, train_t_reg, train_ipm, train_ci)
    print(print_train)
    logging.debug(print_train)

    valid_loss, valid_t_reg, valid_ipm, valid_ci = train_eval.evaluate(model=model,
                                                                       iterator=iterators["valid_iterator"],
                                                                       args=args)
    print_val = "\t Val Loss: {} | t_reg: {}| ipm:{} | ci:{}".format(valid_loss, valid_t_reg, valid_ipm, valid_ci)
    print(print_val)
    logging.debug(print_val)
    if dataset == 'actg':
        pehe, bias = train_eval.test(model=model,
                               iterator=iterators["test_iterator"],
                               args=args)
        print_test = "\t MAE: {}; Bias: {}".format(pehe, bias)
        print(print_test)
        logging.debug(print_test)
        return pehe.detach().cpu().numpy(), bias.detach().cpu().numpy()
    else:
        pehe = train_eval.test(model=model,
                           iterator=iterators["test_iterator"],
                           args=args)
        print_test = "\t PEHE: {}".format(pehe)
        print(print_test)
        logging.debug(print_test)
        return pehe.detach().cpu().numpy()


if __name__ == "__main__":
    pehe_list = []
    for i in range(5):
        s = time.time()
        pehe = run()
        pehe_list.append(pehe)
        e = time.time()
        print(e - s)
    pehe_array = np.array(pehe_list)
    mean = np.mean(pehe_array, axis=0)
    std = np.std(pehe_list, axis=0)
    print(mean, std)
