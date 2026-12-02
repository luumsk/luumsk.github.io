---
layout: paper
title: "Transfer learning approaches for brain metastases screenings"
date: 2024-11-08
venue: "Biomedicines 12(11), 2561"
kind: journal
date_precision: day
container: "Biomedicines"
doi: "10.3390/biomedicines12112561"
authors:
  - { given: "Minh Sao Khue", family: "Luu", me: true }
  - { given: "Bair N.", family: "Tuchinov" }
  - { given: "Victor", family: "Suvorov" }
  - { given: "Roman M.", family: "Kenzhin" }
  - { given: "Evgeniya V.", family: "Amelina" }
  - { given: "Andrey Yu.", family: "Letyagin" }
description: "Background: In this study, we examined the effectiveness of transfer learning in improving automatic segmentation of brain metastases on magnetic resonance imaging scans, with potential applications in preventive exams and remote diagnostics. Methods: We trained three deep learning models on a…"
abstract_source: Crossref
bibtex: |
  @article{Luu_2024,
    title={Transfer Learning Approaches for Brain Metastases Screenings},
    volume={12},
    ISSN={2227-9059},
    url={http://dx.doi.org/10.3390/biomedicines12112561},
    DOI={10.3390/biomedicines12112561},
    number={11},
    journal={Biomedicines},
    publisher={MDPI AG},
    author={Luu, Minh Sao Khue and Tuchinov, Bair N. and Suvorov, Victor and Kenzhin, Roman M. and Amelina, Evgeniya V. and Letyagin, Andrey Yu.},
    year={2024},
    month=Nov,
    pages={2561}
  }
---
Background: In this study, we examined the effectiveness of transfer learning in improving automatic segmentation of brain metastases on magnetic resonance imaging scans, with potential applications in preventive exams and remote diagnostics. Methods: We trained three deep learning models on a public dataset from the ASNR-MICCAI Brain Metastasis Challenge 2024, fine-tuned them on a small private dataset, and compared their performance to models trained from scratch. Results: Results showed that models using transfer learning performed better than scratch-trained models, though the improvement was not statistically substantial. The custom Tversky and Binary Cross-Entropy loss function helped manage class imbalance and reduce false negatives, limiting missed tumor regions. Medical experts noted that, while fine-tuned models worked well with larger, well-defined tumors, they struggled with tiny, scattered tumors in complex cases. Conclusions: This study highlights the potential of transfer learning and tailored loss functions in medical imaging, while also pointing out the models’ limitations in detecting very small tumors in challenging cases.
