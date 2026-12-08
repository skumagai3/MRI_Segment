# MRI_Segment

3D brain tumor segmentation in multimodal MRI, with a 3D U-Net in Keras.
This is a work in progress.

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

## Status

The model has been trained and tested on two datasets: the brain tumor task
of the Medical Segmentation Decathlon, and the BraTS 2021 training data. On
BraTS 2021 it was compared with nnU-Net (Isensee et al. 2021) on exactly the
same cross-validation fold. All results are preliminary: one seed per setup.
On BraTS 2021 this U-Net has been trained and scored on all five folds, and
nnU-Net on the first fold only.

## BraTS 2021: this U-Net and nnU-Net on the same fold

The data are the 1,251 labelled training cases of BraTS 2021 (Baid et al.
2021). I used them as distributed in the BraTS 2023 adult glioma (GLI)
training release on Synapse, and matched each case to its BraTS 2021 id with
the mapping file in that release (`notebooks/04_brats21_data.ipynb`).

The folds are nnU-Net's default 5-fold cross-validation (case ids sorted,
then scikit-learn's `KFold(n_splits=5, shuffle=True, random_state=12345)`),
applied to the BraTS 2021 ids. These are the folds nnU-Net makes for this
data by itself, and both models below use them: nnU-Net v2 through its
`splits_final.json` (`notebooks/05_nnunet_brats21.ipynb`), this U-Net
through `notebooks/07_unet_brats21.ipynb`. The folds split cases, not
patients. 118 patients appear to have two scans in the data (ids ending in
-000 and -001, with the same patient number; I infer this from the naming,
it isn't stated in the data description), and in fold 0, 39 of the 251
held-out cases have the patient's other scan in the training part.

Fold 0, 251 held-out cases, mean over cases (median in brackets):

| | WT Dice | TC Dice | ET Dice | Mean Dice |
|---|---|---|---|---|
| This repo | 0.915 (0.947) | 0.877 (0.951) | 0.825 (0.918) | 0.872 |
| nnU-Net v2, 3D full resolution, 250 epochs | 0.937 (0.959) | 0.920 (0.965) | 0.861 (0.938) | 0.906 |

| | WT HD95 (mm) | TC HD95 (mm) | ET HD95 (mm) |
|---|---|---|---|
| This repo | 7.78 (2.45) | 13.0 (1.41) | 18.6 (1.00) |
| nnU-Net v2, 250 epochs | 5.51 (2.00) | 4.48 (1.00) | 13.1 (1.00) |

HD95 is computed as in the BraTS legacy metric code: when a region is empty
in the prediction or the reference but not both, it is 374 mm. nnU-Net scores
higher in every region, by 0.022 (WT), 0.043 (TC) and 0.037 (ET) in mean
Dice, and on most individual cases. The medians are closer than the means:
most of the difference comes from a small number of cases where this U-Net
fails badly, for example 4 cases where it predicts no tumor core at all.
Cases whose patient has another scan in training score higher for both
models (this repo 0.880, nnU-Net 0.926 mean Dice, over 39 cases) than the
other 212 (0.871 and 0.903).

The two models were trained very differently:

- nnU-Net: 250 epochs of 250 steps with batches of 2 × 128³ crops, about
  62,500 steps, keeping the last epoch. Its default is 1,000 epochs; I
  shortened it to save compute. The published 5-fold result for nnU-Net
  with its default settings on these 1,251 cases is 0.912 mean Dice
  (Isensee et al. 2024).
- This repo: batches of 8 × 96³ crops, 200 steps per epoch, a 50-epoch
  cosine schedule and early stopping after 10 epochs without improvement.
  The epoch kept is picked on 50 of the fold's training cases (5%, drawn by
  patient), so the held-out cases are used only for the final scores.
  Training stopped after 27 epochs, about 5,400 steps, and kept epoch 21.

So this U-Net got to within 0.034 of nnU-Net's mean Dice with about a
twelfth of the training steps and about a seventh of the crop voxels,
because early stopping ended it after 27 epochs. In wall-clock time it
trained for 51 minutes on an NVIDIA L4; nnU-Net trained for about 12 hours
on an NVIDIA T4 (about 175 s per epoch). For the same GPU: my Decathlon runs
used the same network, crops, batches, steps per epoch and validation, and
took 353 to 357 s per epoch on a T4 (three runs of 43 to 75 epochs). At that
rate the 27 epochs here would take about 2.7 hours on a T4. That is an
estimate from other runs, not a measurement on this data.

The shorter training time comes from training on fewer voxels, not from a
faster pipeline. Per voxel, nnU-Net trained faster: seeing as many crop
voxels as nnU-Net did would take this U-Net about 185 epochs, or about
18 hours on a T4 at the same rate.

## BraTS 2021: all five folds

![Two held-out cases of fold 0: FLAIR, T1gd, the reference labels, this U-Net's prediction and nnU-Net's](docs/images/example_best_and_median_fold0.png)

Top: the fold-0 case this U-Net scores best on. Bottom: its median case, so
half of the cases look worse than this. Both are shown at the axial slice
with the most tumor.

Over all five folds, each case scored by the model that didn't train on it:

| Fold | Cases | WT Dice | TC Dice | ET Dice | Mean Dice |
|---|---|---|---|---|---|
| 0 | 251 | 0.915 | 0.877 | 0.825 | 0.872 |
| 1 | 250 | 0.917 | 0.880 | 0.843 | 0.880 |
| 2 | 250 | 0.915 | 0.893 | 0.838 | 0.882 |
| 3 | 250 | 0.927 | 0.901 | 0.876 | 0.902 |
| 4 | 250 | 0.926 | 0.885 | 0.840 | 0.883 |
| All | 1,251 | 0.920 | 0.887 | 0.844 | 0.884 |

The mean Dice is 0.884. For comparison, nnU-Net's published 5-fold result on
the same cases is 0.912 (Isensee et al. 2024), with 1,000 epochs of training
against at most 50 here.

The mean is pulled down by a few dozen cases where the model does badly
(the median case scores well above the mean). In some the model misses a
small tumor core and calls it edema, in a few it misses the tumor almost
entirely, and in others it predicts enhancing tumor where the reference has
none. Section 6 of `notebooks/07_unet_brats21.ipynb` lists these cases and
shows each one.

## Medical Segmentation Decathlon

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
| `notebooks/04_brats21_data.ipynb` | Downloads BraTS 2021 from Synapse, caches each case on Google Drive, checks for duplicate scans and makes the folds |
| `notebooks/05_nnunet_brats21.ipynb` | Trains and scores nnU-Net v2 on the same folds |
| `notebooks/07_unet_brats21.ipynb` | Trains this U-Net on the BraTS 2021 folds, compares it with nnU-Net and plots the cases it does worst on |

## Data

The brain tumor task of the Medical Segmentation Decathlon
(Task01_BrainTumour), licensed CC-BY-SA 4.0: 484 labelled cases, each with
four MRI channels (FLAIR, T1w, T1gd, T2w) and labels for edema,
non-enhancing tumor and enhancing tumor. The cases come from the BraTS 2016
and 2017 challenges, so the BraTS papers are cited below too, as the BraTS
2017 data page asks. Its folds above are nnU-Net's default 5-fold split of
these 484 cases (nnU-Net v1, rebuilt from its code).

The BraTS 2021 training data (Baid et al. 2021): 1,251 labelled cases with
the same four channels and labels for edema, necrotic tumor core and
enhancing tumor, downloaded from Synapse under the BraTS data terms.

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

DeepVoid:

- Kumagai, S., Vogeley, M. S., Aragon-Calvo, M. A., Douglass, K. A.,
  BenZvi, S., Neyrinck, M. 2026, DeepVoid: A Deep Learning Void Detector,
  The Astrophysical Journal 998, 85,
  [doi:10.3847/1538-4357/ae2c80](https://doi.org/10.3847/1538-4357/ae2c80)
- DeepVoid software,
  [doi:10.5281/zenodo.24236525](https://doi.org/10.5281/zenodo.24236525)

## License

MIT. The data are under their own licenses and terms.
