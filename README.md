# MRI_Segment

3D brain tumor segmentation in multimodal MRI, with a 3D U-Net in Keras,
compared with nnU-Net on the same data and folds. This is a work in
progress, and all results so far come from one training run (one seed) per
setup.

## Why I'm interested in this

Medical image segmentation is a direct and impactful application of what I
know about computer vision. My PhD was
[DeepVoid](https://github.com/skumagai3/deepvoid), a 3D U-Net that labels
every cell of a cosmological simulation as void, wall, filament or halo
(Kumagai et al. 2026). Segmenting brain tumors in MRI is a very similar
problem: a 3D volume where every voxel gets one of four classes.

This repo is me bringing DeepVoid to it. The U-Net, loss and training tools
are imported from DeepVoid, and the code here adds what MRI data needs:
many subjects of different sizes, four MRI channels per subject, and the
scores the BraTS challenges use.

## Data and folds

BraTS 2021 (Baid et al. 2021) is the main dataset: 1,251 labelled training
cases, each with four MRI channels (FLAIR, T1w, T1gd, T2w) and labels for
edema, necrotic tumor core and enhancing tumor. I downloaded them from
Synapse under the BraTS data terms, as distributed in the BraTS 2023 adult
glioma (GLI) training release, and matched each case to its BraTS 2021 id
with the mapping file in that release.

The folds are the ones nnU-Net makes for this data by itself: case ids
sorted, then scikit-learn's `KFold(n_splits=5, shuffle=True,
random_state=12345)`. Both models use them. The folds split cases, not
patients. 118 patients appear to have two scans (ids ending in -000 and
-001 with the same patient number; I infer this from the naming, it isn't
stated in the data description), so some held-out cases have the patient's
other scan in training.

The brain tumor task of the Medical Segmentation Decathlon
(Task01_BrainTumour, CC-BY-SA 4.0) was the first dataset: 484 labelled cases
with the same four channels and labels for edema, non-enhancing tumor and
enhancing tumor. The cases come from the BraTS 2016 and 2017 challenges, so
the BraTS papers are cited below too, as the BraTS 2017 data page asks. Many
of its scans are stored more than once, some as rescaled copies, so I
grouped repeated scans and kept each group in one split
(`notebooks/01_data.ipynb`).

## Results on BraTS 2021

### This U-Net, all five folds

Each case is scored by the model that didn't train on it. WT, TC and ET are
the whole tumor, tumor core and enhancing tumor regions.

| Fold | Cases | WT Dice | TC Dice | ET Dice | Mean Dice |
|---|---|---|---|---|---|
| 0 | 251 | 0.915 | 0.877 | 0.825 | 0.872 |
| 1 | 250 | 0.917 | 0.880 | 0.843 | 0.880 |
| 2 | 250 | 0.915 | 0.893 | 0.838 | 0.882 |
| 3 | 250 | 0.927 | 0.901 | 0.876 | 0.902 |
| 4 | 250 | 0.926 | 0.885 | 0.840 | 0.883 |
| All | 1,251 | 0.920 | 0.887 | 0.844 | 0.884 |

nnU-Net's published 5-fold result on the same cases is 0.912 mean Dice
(Isensee et al. 2024), with 1,000 epochs of training against at most 50
here.

![Two held-out cases of fold 0: FLAIR, T1gd, the reference labels, this U-Net's prediction and nnU-Net's](docs/images/example_best_and_median_fold0.png)

Top: the fold-0 case this U-Net scores best on. Bottom: its median case, so
half of the cases look worse than this. Both are shown at the axial slice
with the most tumor.

The median case scores well above the mean, which is pulled down by a few
dozen cases where the model does badly. In some it misses a small tumor
core and calls it edema, in a few it misses the tumor almost entirely, and
in others it predicts enhancing tumor where the reference has none. Section
6 of `notebooks/07_unet_brats21.ipynb` lists and shows these cases.

### Next to nnU-Net on fold 0

I trained nnU-Net v2 (3D full resolution) on fold 0 only. Mean over the 251
held-out cases, median in brackets:

| | WT Dice | TC Dice | ET Dice | Mean Dice |
|---|---|---|---|---|
| This repo | 0.915 (0.947) | 0.877 (0.951) | 0.825 (0.918) | 0.872 |
| nnU-Net v2, 250 epochs | 0.937 (0.959) | 0.920 (0.965) | 0.861 (0.938) | 0.906 |

| | WT HD95 (mm) | TC HD95 (mm) | ET HD95 (mm) |
|---|---|---|---|
| This repo | 7.78 (2.45) | 13.0 (1.41) | 18.6 (1.00) |
| nnU-Net v2, 250 epochs | 5.51 (2.00) | 4.48 (1.00) | 13.1 (1.00) |

HD95 follows the BraTS legacy metric code: when a region is empty in the
prediction or the reference but not both, it is 374 mm. nnU-Net scores
higher in every region and on most cases. The medians are closer than the
means because most of the gap comes from a few cases where this U-Net fails
badly, for example 4 where it predicts no tumor core at all. The 39 cases
whose patient has another scan in training score higher for both models
than the other 212.

The two were trained very differently:

| | This repo | nnU-Net v2 |
|---|---|---|
| Crops per batch | 8 × 96³ | 2 × 128³ |
| Steps per epoch | 200 | 250 |
| Schedule | 50-epoch cosine, early stopping after 10 epochs without improvement | 250 epochs (its default is 1,000; I shortened it to save compute) |
| Epoch kept | best on 50 of the fold's training cases (5%, drawn by patient) | last |
| Epochs run | 27, kept epoch 21 | 250 |
| Total steps | about 5,400 | about 62,500 |
| Training time | 51 min on an NVIDIA L4 | about 12 h on an NVIDIA T4 |

So this U-Net saw about a seventh of nnU-Net's crop voxels. Its shorter
training time comes from that, not from a faster pipeline: per voxel,
nnU-Net trained faster. On a T4 the 27 epochs would take about 2.7 hours,
estimated from the Decathlon runs below, which used the same network, crops
and steps per epoch (not measured on this data).

### How sure the U-Net is

For each voxel, the uncertainty of a region is the entropy of the
network's region score (its softmax outputs summed over the region's
labels), rescaled to 0 to 100. It comes from the same single prediction as
the Dice scores above, with no dropout or test-time augmentation
(`notebooks/06_uncertainty.ipynb`). Two checks, over all 1,251 held-out
cases:

- The QU-BraTS score (Mehta et al. 2022): voxels above an uncertainty
  threshold are set aside, and the score rewards a Dice that rises on the
  voxels left while penalizing correct voxels set aside. 1 is best.
- Calibration: whether voxels with a region score of, say, 0.7 are in the
  region 70% of the time, measured with the expected calibration error
  (ECE; Guo et al. 2017) over brain voxels in 20 equal-width bins.

| Region | QU-BraTS score | ECE, all brain voxels | ECE, scores 0.05 to 0.95 | Spearman, uncertainty vs Dice |
|---|---|---|---|---|
| WT | 0.943 | 0.0035 | 0.080 | -0.763 |
| TC | 0.938 | 0.0025 | 0.15 | -0.835 |
| ET | 0.921 | 0.0017 | 0.13 | -0.760 |

The QU-BraTS scores are means over cases and differ between folds by a
standard deviation of at most 0.007. The challenge that introduced the
score was run on the BraTS 2020 test set, which is no longer available, so
these can't be compared with its results. The standard ECE is small mostly
because over 90% of brain voxels have a score near 0 and are indeed
outside the tumor. Leaving out the lowest and highest bins (my cut, not a
standard definition) shows that in between the scores are too close to 0
and 1: they are overconfident. The last column is the rank correlation,
over cases, between a case's mean uncertainty in its predicted region and
its Dice: cases with higher uncertainty tend to have a lower Dice.

![Reliability of the region scores over the 1,251 held-out cases](docs/images/reliability_5fold.png)

## Results on the Medical Segmentation Decathlon

On my own split, grouped by repeated scans: trained on 338 subjects, the
epoch with the best validation score kept (epoch 50 of 57), and scored on 73
held-out test subjects. These numbers can't be compared directly with
published results.

| Region | Mean Dice | Median Dice | Mean HD95 (mm) |
|---|---|---|---|
| Whole tumor (WT) | 0.911 | 0.925 | 6.20 |
| Tumor core (TC) | 0.787 | 0.889 | 10.3 |
| Enhancing tumor (ET) | 0.748 | 0.867 | 6.37 |

In 3 of the 73 subjects the model found no enhancing tumor where there was
some. Their ET Dice is 0 and their HD95 is undefined, so the ET HD95 is the
mean over the other 70.

To compare with nnU-Net's published numbers, I also trained the same setup
on nnU-Net's default 5-fold split of the 484 cases (nnU-Net v1, rebuilt from
its code; `CV_FOLD` in `notebooks/03_crop_comparison.ipynb`). Mean Dice per
label, each case scored once by the model that didn't train on it:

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

Two caveats on these folds. Here the epoch kept was picked on the same
held-out cases it was scored on, while nnU-Net keeps its last epoch; nnU-Net
also trains on 128³ crops and for much longer. And because the folds split
cases, not patients, 259 of the 484 cases share a brain mask with a case in
their fold's training set, most of them because a rescaled copy of the same
scan is there. Those 259 score 0.817 / 0.584 / 0.818 and the other 225 score
0.769 / 0.602 / 0.732, so edema and enhancing tumor scores on these folds,
nnU-Net's included, are probably higher than they would be on new patients.

## Notebooks

They're written for Google Colab and run top to bottom with "Run all".

| Notebook | What it does |
|---|---|
| `notebooks/01_data.ipynb` | Downloads the Decathlon data, caches each subject cropped to the brain on Google Drive, finds repeated scans, splits the cases into train, validation and test, and plots the data |
| `notebooks/02_smoke.ipynb` | A short training on 8 subjects to check that everything runs, and to time it |
| `notebooks/03_crop_comparison.ipynb` | Compares 96³ crops at batch 8 (DeepVoid's default) with 128³ crops at batch 2 (nnU-Net's choice for this dataset) |
| `notebooks/04_brats21_data.ipynb` | Downloads BraTS 2021 from Synapse, caches each case on Google Drive, checks for duplicate scans and makes the folds |
| `notebooks/05_nnunet_brats21.ipynb` | Trains and scores nnU-Net v2 on the same folds |
| `notebooks/06_uncertainty.ipynb` | Voxel-wise uncertainty of this U-Net's predictions on the held-out cases, scored with the QU-BraTS score and calibration checks |
| `notebooks/07_unet_brats21.ipynb` | Trains this U-Net on the BraTS 2021 folds, compares it with nnU-Net and plots the cases it does worst on |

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
- Isensee, F., Wald, T., Ulrich, C., et al. 2024, nnU-Net Revisited: A
  Call for Rigorous Validation in 3D Medical Image Segmentation,
  [arXiv:2404.09556](https://arxiv.org/abs/2404.09556)

Uncertainty:

- Mehta, R., Filos, A., Baid, U., et al. 2022, QU-BraTS: MICCAI BraTS 2020
  Challenge on Quantifying Uncertainty in Brain Tumor Segmentation -
  Analysis of Ranking Scores and Benchmarking Results, Journal of Machine
  Learning for Biomedical Imaging 2022:026,
  [arXiv:2112.10074](https://arxiv.org/abs/2112.10074)
- Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. 2017, On Calibration of
  Modern Neural Networks, ICML,
  [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)

DeepVoid:

- Kumagai, S., Vogeley, M. S., Aragon-Calvo, M. A., Douglass, K. A.,
  BenZvi, S., Neyrinck, M. 2026, DeepVoid: A Deep Learning Void Detector,
  The Astrophysical Journal 998, 85,
  [doi:10.3847/1538-4357/ae2c80](https://doi.org/10.3847/1538-4357/ae2c80)
- DeepVoid software,
  [doi:10.5281/zenodo.24236525](https://doi.org/10.5281/zenodo.24236525)

## License

MIT. The data are under their own licenses and terms.
