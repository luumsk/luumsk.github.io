---
layout: paper
title: "Dataset-specific encoding of image content underlies cross-dataset failure in brain MRI foundation models"
date: 2026-10-09
venue: "arXiv:2610.13027"
kind: preprint
date_precision: day
arxiv: "2610.13027"
# post: /blog/2026/why-frozen-mri-features-break-on-new-datasets/  # re-enable when the post is republished
authors:
  - { given: "Minh Sao Khue", family: "Luu", me: true }
  - { given: "Bair N.", family: "Tuchinov" }
description: "Frozen features of brain MRI foundation models lose accuracy on new datasets, a failure usually blamed on the features encoding where each scan came from. We show that the failure lies elsewhere. Across 17 public datasets and eight frozen representations, every representation recognizes the MRI…"
abstract_source: arXiv
bibtex: |
  @article{luu2026_mri,
    title={Dataset-specific encoding of image content underlies cross-dataset failure in brain MRI foundation models},
    author={Luu, Minh Sao Khue and Tuchinov, Bair N.},
    journal={arXiv preprint arXiv:2610.13027},
    year={2026}
  }
---
Frozen features of brain MRI foundation models lose accuracy on new datasets, a failure usually blamed on the features encoding where each scan came from. We show that the failure lies elsewhere. Across 17 public datasets and eight frozen representations, every representation recognizes the MRI sequence within each dataset, yet most fail on an unseen one. The cause is neither dataset encoding nor a shift of each dataset: the content itself is encoded along different directions in each dataset. This explains which datasets fail, for the sequence and for sex, and why removing the dataset signal with INLP, LEACE, CORAL or adversarial training never improves sequence transfer. Only the broadly pretrained 3DINO and SAM-Med3D encode the sequence consistently enough to transfer; the brain-specific BrainIAC and BrainFM do no better than an untrained network. Code is available at https://github.com/BrainFM/brainfm-profiler/tree/main/representation_utility.
