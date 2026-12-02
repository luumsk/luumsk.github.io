---
layout: paper
title: "Glioblastoma MRI dataset with standardized preprocessing, expert-validated segmentation, and MGMT profiling"
date: 2026-08-07
venue: "Scientific Data 13, 1213"
kind: journal
date_precision: day
container: "Scientific Data"
doi: "10.1038/s41597-026-07953-2"
authors:
  - { given: "Elena", family: "Filimonova" }
  - { given: "Augusto", family: "Leone" }
  - { given: "Francesco", family: "Carbone" }
  - { given: "Matteo", family: "Zoli" }
  - { given: "Jamil", family: "Rzaev" }
  - { given: "Mariya", family: "Schukina" }
  - { given: "Alessandro", family: "Carretta" }
  - { given: "Andrea", family: "Bianconi" }
  - { given: "Fabio", family: "Cofano" }
  - { given: "Alberto", family: "Morello" }
  - { given: "Daniele", family: "Armocida" }
  - { given: "Uwe", family: "Spetzger" }
  - { given: "Safwan", family: "Roumia" }
  - { given: "Veronica", family: "Di Napoli" }
  - { given: "Nicola Pio", family: "Fochi" }
  - { given: "Ruth", family: "Lau" }
  - { given: "Valeria", family: "Internò" }
  - { given: "Guido", family: "Giordano" }
  - { given: "Antonello", family: "Curcio" }
  - { given: "Arianna", family: "Rustici" }
  - { given: "Flavio", family: "Angileri" }
  - { given: "Diego", family: "Mazzatenta" }
  - { given: "Francesco", family: "Signorelli" }
  - { given: "Camillo", family: "Porta" }
  - { given: "Diego", family: "Garbossa" }
  - { given: "Minh Sao Khue", family: "Luu", me: true }
  - { given: "Margaret", family: "Benedichuk" }
  - { given: "Ahsan", family: "Shakoor" }
  - { given: "Bair", family: "Tuchinov" }
  - { given: "Antonio", family: "Colamaria" }
description: "Glioblastoma research increasingly relies on large, well-curated imaging datasets that combine standardized MRI data, accurate tumor segmentations, and molecular profiling. We constructed a multi-center dataset of preoperative MRI scans from 337 patients with histologically confirmed primary…"
abstract_source: OpenAlex
bibtex: |
  @article{Filimonova_2026,
    title={Glioblastoma MRI Dataset with Standardized Preprocessing, Expert-Validated Segmentation, and MGMT Profiling},
    volume={13},
    ISSN={2052-4463},
    url={http://dx.doi.org/10.1038/s41597-026-07953-2},
    DOI={10.1038/s41597-026-07953-2},
    number={1},
    journal={Scientific Data},
    publisher={Springer Science and Business Media LLC},
    author={Filimonova, Elena and Leone, Augusto and Carbone, Francesco and Zoli, Matteo and Rzaev, Jamil and Schukina, Mariya and Carretta, Alessandro and Bianconi, Andrea and Cofano, Fabio and Morello, Alberto and Armocida, Daniele and Spetzger, Uwe and Roumia, Safwan and Di Napoli, Veronica and Fochi, Nicola Pio and Lau, Ruth and Internò, Valeria and Giordano, Guido and Curcio, Antonello and Rustici, Arianna and Angileri, Flavio and Mazzatenta, Diego and Signorelli, Francesco and Porta, Camillo and Garbossa, Diego and Luu, Minh Sao Khue and Benedichuk, Margaret and Shakoor, Ahsan and Tuchinov, Bair and Colamaria, Antonio},
    year={2026},
    month=Aug }
---
Glioblastoma research increasingly relies on large, well-curated imaging datasets that combine standardized MRI data, accurate tumor segmentations, and molecular profiling. We constructed a multi-center dataset of preoperative MRI scans from 337 patients with histologically confirmed primary glioblastoma collected across eight hospitals. All cases include T1-weighted (pre- and post-contrast), T2-weighted, and FLAIR sequences. Images underwent systematic quality assessment, BIDS organization, defacing, skull stripping, and linear registration to the MNI152 template. Tumor segmentation was performed using a SegResNet CNN model following the BraTS labeling convention, with all masks reviewed and manually refined by neuroradiologists. MGMT promoter methylation status was determined for all patients. This dataset provides a robust, clinically representative resource for radiomics, deep learning, and radiogenomic research in glioblastoma, supporting concrete downstream tasks including automated segmentation benchmarking (mean Dice = 0.94) and MGMT methylation prediction (baseline ACC = 0.60). Its multi-center origin, comprehensive preprocessing, expert-refined segmentations, and complete MGMT annotations address limitations of existing datasets and support the development and validation of reproducible imaging biomarkers.
