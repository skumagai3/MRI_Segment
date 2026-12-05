# MRI_Segment

3D brain tumor segmentation in multimodal MRI, with a 3D U-Net in Keras.
This is a work in progress.

## Why

My PhD was [DeepVoid](https://github.com/skumagai3/deepvoid), a 3D U-Net
that labels every cell of a cosmological simulation as void, wall, filament
or halo (Kumagai et al. 2026). Segmenting brain tumors in MRI is a very
similar problem: a 3D volume where every voxel gets one of four classes.

I'm really interested in medical image segmentation because it's such a
direct and impactful application of what I know about computer vision.
This repo is me bringing DeepVoid to it. The U-Net, loss and training tools
are imported from DeepVoid, and the code here adds what MRI data needs:
many subjects of different sizes, four MRI channels per subject, and the
scores the BraTS challenges use.

## Status

The data notebook has run on the full dataset, and the first training runs
have finished. Their results are below and are preliminary.

## Preliminary results

One training run (one seed) with 96³ crops at batch 8, trained on 338
subjects. The model from the epoch with the best validation score (epoch 50
of 57) was scored on 73 held-out test subjects. Repeated scans of the same
patient are always kept in the same split (see `notebooks/01_data.ipynb`).
This is my own split, so these numbers can't be compared directly with
published results.

| Region | Mean Dice | Median Dice | Mean HD95 (mm) |
|---|---|---|---|
| Whole tumor (WT) | 0.911 | 0.925 | 6.20 |
| Tumor core (TC) | 0.787 | 0.889 | 10.3 |
| Enhancing tumor (ET) | 0.748 | 0.867 | 6.37 |

Mean Dice per label: edema 0.823, non-enhancing tumor 0.590, enhancing
tumor 0.748.

In 3 of the 73 test subjects the model found no enhancing tumor where there
was some, so those get an ET Dice of 0. HD95 isn't defined for them, which
means the ET HD95 is the mean over the other 70.

To compare with published numbers, I also trained the same setup on all
five folds of nnU-Net's default 5-fold cross-validation of the 484 cases
(rebuilt from nnU-Net's code; `CV_FOLD` in
`notebooks/03_crop_comparison.ipynb`). Each case is scored once, by the model
that didn't train on it, and the table gives the mean over all 484.

| Mean Dice | Edema | Non-enhancing | Enhancing |
|---|---|---|---|
| This repo, my split (73 test subjects) | 0.823 | 0.590 | 0.748 |
| This repo, nnU-Net's 5 folds (484 cases) | 0.795 | 0.593 | 0.778 |
| nnU-Net, 5-fold cross-validation (Isensee et al. 2021, Table F.2) | 0.810 | 0.620 | 0.793 |

Mean region Dice for each fold:

| Fold | WT | TC | ET |
|---|---|---|---|
| 0 | 0.897 | 0.793 | 0.760 |
| 1 | 0.901 | 0.822 | 0.764 |
| 2 | 0.902 | 0.822 | 0.779 |
| 3 | 0.891 | 0.807 | 0.827 |
| 4 | 0.904 | 0.817 | 0.761 |

Each fold is one run with one seed, and the epoch kept was picked on the same
held-out cases it was scored on, while nnU-Net keeps its last epoch. nnU-Net
also trains on 128³ crops instead of 96³, and for much longer. Its folds are
split by case, not by patient, so 259 of the 484 cases share a brain mask
with a case in their fold's training set, most of them because a rescaled
copy of the same scan is there. Those 259 score 0.817 / 0.584 / 0.818 and the
other 225 score 0.769 / 0.602 / 0.732, so edema and enhancing tumor scores
on these folds, nnU-Net's included, are probably higher than they would be on
new patients.

## Notebooks

They're written for Google Colab and run top to bottom with "Run all".

| Notebook | What it does |
|---|---|
| `notebooks/01_data.ipynb` | Downloads the data, caches each subject cropped to the brain on Google Drive, finds repeated scans, splits the cases into train, validation and test, and plots the data |
| `notebooks/02_smoke.ipynb` | A short training on 8 subjects to check that everything runs, and to time it |
| `notebooks/03_crop_comparison.ipynb` | Compares 96³ crops at batch 8 (DeepVoid's default) with 128³ crops at batch 2 (nnU-Net's choice for this dataset) |

## Data

The brain tumor task of the Medical Segmentation Decathlon
(Task01_BrainTumour), licensed CC-BY-SA 4.0: 484 labelled cases, each with
four MRI channels (FLAIR, T1w, T1gd, T2w) and labels for edema,
non-enhancing tumor and enhancing tumor. The cases come from the BraTS 2016
and 2017 challenges, so the BraTS papers are cited below too, as the BraTS
2017 data page asks.

## Future work

Train and test on the BraTS 2021 data (Baid et al. 2021). It's larger than
this task, with 1,251 labelled training cases, and every case's labels were
reviewed by neuroradiologists for 2021. Access is through a Synapse
registration, and the validation labels are hidden, so validation scores come
from the challenge's online evaluation.

## References

Data:

- Simpson, A. L., Antonelli, M., Bakas, S., et al. 2019, A large annotated
  medical image dataset for the development and evaluation of segmentation
  algorithms, [arXiv:1902.09063](https://arxiv.org/abs/1902.09063)
- Antonelli, M., Reinke, A., Bakas, S., et al. 2022, The Medical
  Segmentation Decathlon, Nature Communications 13,
  [doi:10.1038/s41467-022-30695-9](https://doi.org/10.1038/s41467-022-30695-9)
- Menze, B. H., Jakab, A., Bauer, S., et al. 2015, The Multimodal Brain
  Tumor Image Segmentation Benchmark (BRATS), IEEE Transactions on Medical
  Imaging 34, 1993-2024,
  [doi:10.1109/TMI.2014.2377694](https://doi.org/10.1109/TMI.2014.2377694)
- Bakas, S., Akbari, H., Sotiras, A., et al. 2017, Advancing The Cancer
  Genome Atlas glioma MRI collections with expert segmentation labels and
  radiomic features, Scientific Data 4, 170117,
  [doi:10.1038/sdata.2017.117](https://doi.org/10.1038/sdata.2017.117)
- Bakas, S., Reyes, M., Jakab, A., et al. 2018, Identifying the Best Machine
  Learning Algorithms for Brain Tumor Segmentation, Progression Assessment,
  and Overall Survival Prediction in the BRATS Challenge,
  [arXiv:1811.02629](https://arxiv.org/abs/1811.02629)
- Bakas, S., Akbari, H., Sotiras, A., et al. 2017, Segmentation Labels and
  Radiomic Features for the Pre-operative Scans of the TCGA-GBM collection,
  The Cancer Imaging Archive,
  [doi:10.7937/K9/TCIA.2017.KLXWJJ1Q](https://doi.org/10.7937/K9/TCIA.2017.KLXWJJ1Q)
- Bakas, S., Akbari, H., Sotiras, A., et al. 2017, Segmentation Labels and
  Radiomic Features for the Pre-operative Scans of the TCGA-LGG collection,
  The Cancer Imaging Archive,
  [doi:10.7937/K9/TCIA.2017.GJQ7R0EF](https://doi.org/10.7937/K9/TCIA.2017.GJQ7R0EF)
- Baid, U., Ghodasara, S., Mohan, S., et al. 2021, The RSNA-ASNR-MICCAI
  BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic
  Classification, [arXiv:2107.02314](https://arxiv.org/abs/2107.02314)

Methods (the crop size, tumor sampling, normalization and scoring rules
used here come from these, as the notebooks say where they're used):

- Isensee, F., Jaeger, P. F., Kohl, S. A. A., Petersen, J., Maier-Hein,
  K. H. 2021, nnU-Net: a self-configuring method for deep learning-based
  biomedical image segmentation, Nature Methods 18, 203-211,
  [doi:10.1038/s41592-020-01008-z](https://doi.org/10.1038/s41592-020-01008-z);
  page and table numbers in the notebooks refer to the arXiv version,
  [arXiv:1904.08128v2](https://arxiv.org/abs/1904.08128v2)
- Isensee, F., Jaeger, P. F., Full, P. M., Vollmuth, P., Maier-Hein, K. H.
  2020, nnU-Net for Brain Tumor Segmentation,
  [arXiv:2011.00848](https://arxiv.org/abs/2011.00848)

DeepVoid:

- Kumagai, S., Vogeley, M. S., Aragon-Calvo, M. A., Douglass, K. A.,
  BenZvi, S., Neyrinck, M. 2026, DeepVoid: A Deep Learning Void Detector,
  The Astrophysical Journal 998, 85,
  [doi:10.3847/1538-4357/ae2c80](https://doi.org/10.3847/1538-4357/ae2c80)
- DeepVoid software,
  [doi:10.5281/zenodo.24236525](https://doi.org/10.5281/zenodo.24236525)

## License

MIT. The data are under their own license (CC-BY-SA 4.0).
