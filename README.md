# MRI_Segment

3D semantic segmentation of brain tumours in multimodal MRI with a 3D U-Net written in Keras.

Data: the Medical Segmentation Decathlon brain tumour task (Task01_BrainTumour): 484 labelled cases, four MRI channels (FLAIR, T1w, T1gd, T2w) at 1 mm, labels edema, non-enhancing tumour and enhancing tumour. CC-BY-SA 4.0.

## Notebooks

| Notebook | What it does |
|---|---|
| `notebooks/01_data.ipynb` | Downloads the data, caches each subject cropped to the brain on Google Drive, splits subjects into train / validation / test, and plots the channels, label counts, intensity distributions and brain sizes |

The notebooks are written for Google Colab and run top to bottom with "Run all".
