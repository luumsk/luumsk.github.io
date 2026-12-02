---
layout: paper
title: "Improving brain tumor multiclass classification with semantic features"
date: 2022-07-07
venue: "IEEE CSGB 2022"
kind: conference
date_precision: day
container: "2022 Ural-Siberian Conference on Computational Technologies in Cognitive Science, Genomics and Biomedicine (CSGB)"
doi: "10.1109/CSGB56354.2022.9865366"
authors:
  - { given: "Minh Sao Khue", family: "Luu", me: true }
  - { given: "Evgeniy", family: "Pavlovskiy" }
description: "Histopathological examination of biopsy tissues is still utilized to diagnose and classify brain cancers today. The current approach is inconvenient, time-consuming, and prone to human mistake. These disadvantages emphasize the significance of establishing a fully automated deep learning-based…"
abstract_source: OpenAlex
bibtex: |
  @inproceedings{Sao_Khue_2022,
    title={Improving Brain Tumor Multiclass Classification With Semantic Features},
    url={http://dx.doi.org/10.1109/CSGB56354.2022.9865366},
    DOI={10.1109/csgb56354.2022.9865366},
    booktitle={2022 Ural-Siberian Conference on Computational Technologies in Cognitive Science, Genomics and Biomedicine (CSGB)},
    publisher={IEEE},
    author={Luu, Minh Sao Khue and Pavlovskiy, Evgeniy},
    year={2022},
    month=July,
    pages={150–154}
  }
---
Histopathological examination of biopsy tissues is still utilized to diagnose and classify brain cancers today. The current approach is inconvenient, time-consuming, and prone to human mistake. These disadvantages emphasize the significance of establishing a fully automated deep learning-based system for classifying brain tumors. In this paper, we suggest an approach to improve the classification for four types of brain tumors by providing the classifier with segmentation as semantic features. 1,452 multi model magnetic resonance images from the Siberian Brain Tumor Dataset (SBT) are used for training, validation, and testing. The training and validation are implemented with our experimental simple convolutional neural network and a pre-trained VGG16. Best performed models are selected and tested on both SBT and the Brain Tumor Segmentation Challenge 2020 dataset (BraTS). The models with segmentation outperform all models without segmentation on the same dataset. We also found that, compare to a general purposed network such as VGG16, a simple convolutional neural network trained on a specific task have better generalization when tested with a public dataset.
