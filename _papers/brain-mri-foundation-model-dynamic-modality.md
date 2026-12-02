---
layout: paper
title: "A foundation model for brain MRI with dynamic modality integration"
date: 2026-03-14
venue: "AAAI-26 (Student Abstract), Singapore"
kind: conference
date_precision: day
container: "Proceedings of the AAAI Conference on Artificial Intelligence"
doi: "10.1609/aaai.v40i48.42245"
arxiv: "2511.03014"
authors:
  - { given: "Minh Sao Khue", family: "Luu", me: true }
  - { given: "Bair N.", family: "Tuchinov" }
description: "We introduce a single–backbone foundation model for brain MRI that supports dynamic modality integration: it operates with arbitrary, possibly unseen, combinations of MRI sequences at pretrain and transfer. The encoder is conditioned by text-derived modality embeddings via conditional layer…"
abstract_source: Crossref
bibtex: |
  @article{Luu_2026,
    title={A Foundation Model for Brain MRI with Dynamic Modality Integration (Student Abstract)},
    volume={40},
    ISSN={2159-5399},
    url={http://dx.doi.org/10.1609/aaai.v40i48.42245},
    DOI={10.1609/aaai.v40i48.42245},
    number={48},
    journal={Proceedings of the AAAI Conference on Artificial Intelligence},
    publisher={Association for the Advancement of Artificial Intelligence (AAAI)},
    author={Luu, Minh Sao Khue and Tuchinov, Bair N.},
    year={2026},
    month=Mar,
    pages={41290–41292}
  }
---
We introduce a single–backbone foundation model for brain MRI that supports dynamic modality integration: it operates with arbitrary, possibly unseen, combinations of MRI sequences at pretrain and transfer. The encoder is conditioned by text-derived modality embeddings via conditional layer normalization, while a variance–covariance penalty discourages feature collapse. Unlike expert-based designs that grow with each new sequence, our approach scales without adding modality-specific branches. Pretrained self-supervised on ∼60,000 heterogeneous MRIs, the model learns modality-aware yet modality-agnostic features. We outline evaluation on segmentation and classification under missing/unseen modalities and cross-center shifts, and present early feasibility on multiple sclerosis lesion segmentation under limited data. This work moves toward robust, protocol-agnostic MRI foundation models suited to real clinical variability.
