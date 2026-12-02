---
layout: paper
title: "A structured review and quantitative profiling of public brain MRI datasets for foundation model development"
date: 2025-12-18
venue: "Journal of Imaging 11(12), 454"
kind: journal
date_precision: day
container: "Journal of Imaging"
doi: "10.3390/jimaging11120454"
authors:
  - { given: "Minh Sao Khue", family: "Luu", me: true }
  - { given: "Margaret V.", family: "Benedichuk" }
  - { given: "Ekaterina I.", family: "Roppert" }
  - { given: "Roman M.", family: "Kenzhin" }
  - { given: "Bair N.", family: "Tuchinov" }
description: "The development of foundation models for brain MRI depends critically on the scale, diversity, and consistency of available data, yet systematic assessments of these factors remain scarce. In this study, we analyze 54 publicly accessible brain MRI datasets encompassing over 538,031 scans to…"
abstract_source: Crossref
bibtex: |
  @article{Luu_2025,
    title={A Structured Review and Quantitative Profiling of Public Brain MRI Datasets for Foundation Model Development},
    volume={11},
    ISSN={2313-433X},
    url={http://dx.doi.org/10.3390/jimaging11120454},
    DOI={10.3390/jimaging11120454},
    number={12},
    journal={Journal of Imaging},
    publisher={MDPI AG},
    author={Luu, Minh Sao Khue and Benedichuk, Margaret V. and Roppert, Ekaterina I. and Kenzhin, Roman M. and Tuchinov, Bair N.},
    year={2025},
    month=Dec,
    pages={454}
  }
---
The development of foundation models for brain MRI depends critically on the scale, diversity, and consistency of available data, yet systematic assessments of these factors remain scarce. In this study, we analyze 54 publicly accessible brain MRI datasets encompassing over 538,031 scans to provide a structured, multi-level overview tailored to foundation model development. At the dataset level, we characterize modality composition, disease coverage, and dataset scale, revealing strong imbalances between large healthy cohorts and smaller clinical populations. At the image level, we quantify voxel spacing, orientation, and intensity distributions across 14 representative datasets, demonstrating substantial heterogeneity that can influence representation learning. We then perform a quantitative evaluation of preprocessing variability, examining how intensity normalization, bias field correction, skull stripping, spatial registration, and interpolation alter voxel statistics and geometry. While these steps improve within-dataset consistency, residual differences persist between datasets. Finally, a feature-space case study using a 3D DenseNet121 shows measurable residual covariate shift after standardized preprocessing, confirming that harmonization alone cannot eliminate inter-dataset bias. Together, these analyses provide a unified characterization of variability in public brain MRI resources and emphasize the need for preprocessing-aware and domain-adaptive strategies in the design of generalizable brain MRI foundation models.
