# MISC
This is the source code of Multiple Imputation with Shadow Calibration (MISC).



## Hardware Environment

- Operating System: Ubuntu 18.04.4 LTS
- CUDA Version: 12.0
- CPU: Intel Xeon Gold 6240 (2.60 GHz, 72 cores)
- GPU: NVIDIA GeForce RTX 3090 (24 GB memory)



## Software Environment

-  Python: 3.10.14
- PyTorch: 2.4.0
- EconML: 0.16.0
- CausalML: 0.15.5
- scikit-survival: 0.24.1
- scikit-learn: 1.6.1
- NumPy: 1.26.4
- SciPy: 1.15.2
- Pandas: 2.2.2
- Joblib: 1.4.2



## Hyper-parameters

For imputation approaches, the maximum time horizon serves as a critical truncation parameter. To account for the varying survival distributions and censoring rates across different domains, ℎis adaptively calibrated for each dataset to ensure a balance between information retention and imputation reliability. Configurations are as follows:

- MIMIC-III: 29
- ACTG 175: 30
- E-commerce: 25



## Run the Code

Configurations can be globally set in `confs/conf_[dataset].py`, and import the corresponding file in each execution.

To train the representation learning model for shadow variables:

```
python step1_train_sv.py
```

To further select the valid shadow variables:

```
python step2_select_sv.py
```

To train distribution estimators for sample calibration:

```
python step3_train_pnet_z.py
python step4_train_pnet.py
python step5_train_or.py
```

To impute censored samples and estimate causal effects:

```
python step6_misc.py
```



## Baselines

All baseline methods are implemented in accordance with their original open-source repositories, which are available at:

- T-learner https://github.com/nab1779321/HTEsurv
- X-learner https://github.com/nab1779321/HTEsurv
- CSA https://github.com/paidamoyo/counterfactual_survival_analysis
- CSF https://github.com/grf-labs/grf
- RIST https://github.com/tomer1812/mistr
- MISTR https://github.com/tomer1812/mistr
- DCSurvival https://github.com/WeijiaZhang24/DCSurvival

To run the imputation-based baselines, you need firstly run:

```
python run_qrist.py
```

The, you can run RIST or MISTR by:

```
python run_rist.py	or
python run_mistr.py
```

To run the other baselines by:

```
python run_tlearner.py	or
python run_xlearner.py	or
python run_csa.py				or
python run_csf.py				or
python run_copula.py
```



## Citation

```
@inproceedings{wang2026causal,
author = {Wang, Yingrong and Li, Baohong and Jin, Dian and He, Yi and Wu, Anpeng and Shao, Yujie and Shen, Dong and Kuang, Kun},
title = {Causal Effect Estimation under Informative Censoring: A Multiple-Imputation Approach with Shadow Calibration},
year = {2026},
booktitle = {Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2},
pages = {5113–5124},
numpages = {12}
}
```



## Contact

If you have any questions, you can contact us by [wangyingrong@zju.edu.cn](mailto:wangyingrong@zju.edu.cn).

