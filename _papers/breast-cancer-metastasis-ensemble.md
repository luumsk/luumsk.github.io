---
layout: paper
title: "Harnessing ensemble machine learning models for timely diagnosis of breast cancer metastasis: a case study on CatBoost, XGBoost, and LGBM"
date: 2024-06-28
venue: "IEEE EDM 2024"
kind: conference
date_precision: day
container: "2024 IEEE 25th International Conference of Young Professionals in Electron Devices and Materials (EDM)"
doi: "10.1109/EDM61683.2024.10615210"
authors:
  - { given: "Minh Sao Khue", family: "Luu", me: true }
  - { given: "Santanu", family: "Banerjee" }
  - { given: "Evgeniy N.", family: "Pavlovskiy" }
  - { given: "Bair N.", family: "Tuchinov" }
description: "This study employs three advanced gradient boosting machine learning algorithms to assess potential disparities in healthcare delivery. We specifically investigate which factors contribute to a patient’s timely diagnosis of metastatic breast cancer using a public healthcare dataset. Our approach…"
abstract_source: OpenAlex
bibtex: |
  @inproceedings{Luu_2024,
    title={Harnessing Ensemble Machine Learning Models for Timely Diagnosis of Breast Cancer Metastasis: A Case Study on CatBoost, XGBoost, and LGBM},
    url={http://dx.doi.org/10.1109/EDM61683.2024.10615210},
    DOI={10.1109/edm61683.2024.10615210},
    booktitle={2024 IEEE 25th International Conference of Young Professionals in Electron Devices and Materials (EDM)},
    publisher={IEEE},
    author={Luu, Minh Sao Khue and Banerjee, Santanu and Pavlovskiy, Evgeniy N. and Tuchinov, Bair N.},
    year={2024},
    month=June,
    pages={2320–2325}
  }
---
This study employs three advanced gradient boosting machine learning algorithms to assess potential disparities in healthcare delivery. We specifically investigate which factors contribute to a patient’s timely diagnosis of metastatic breast cancer using a public healthcare dataset. Our approach involves training and testing three separate models, as well as an ensemble model with automatically optimized weights. The models try to predict whether patients received a diagnosis of metastatic breast cancer within 90 days. Each model has different preprocessing and feature selection steps. The hyperparameter optimization is performed using the Optuna library in Python. Models are evaluated on the Kaggle platform, with our metrics indicating strong predictive performance; Categorical Boosting achieved an Area Under the Receiver Operating Characteristic Curve score of 0.813, Extreme Gradient Boosting reached 0.808, Light Gradient Boosting Machine scored 0.805, and the ensemble model culminated at 0.808. Additionally, we analyze the set of features being used by all the best models and examine the impact of hyperparameters on the models’ overall performance.
