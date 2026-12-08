# Comparative Analysis of CNNs and Vision Transformers for Age Estimation

This is the official implementation of the paper "Comparative Analysis of CNNs and Vision Transformers for Age Estimation", Jornadas de Automática 2025
([paper](https://www.researchgate.net/publication/395164166_Comparative_Analysis_of_CNNs_and_Vision_Transformers_for_Age_Estimation)).

![Architecture Pipeline](Pipeline_Journadas_Automatica.png)

## Models

| Type | Model | Pretrained weights |
|---|---|---|
| CNN | ResNet50 | torchvision (ImageNet) |
| CNN | VGG16 | torchvision (ImageNet) |
| CNN | EfficientNet-B0 | torchvision (ImageNet) |
| Transformer | ViT | `google/vit-base-patch16-224` (Hugging Face) |
| Transformer | Swin | `microsoft/swin-base-patch4-window7-224` (Hugging Face) |
| Transformer | CaiT | `cait_s24_224.fb_dist_in1k` (timm) |

Each model has a training and a test script for FG-NET and UTKFace:

- `<Dataset>_<Model>_Baseline_Train.py`: 5-fold cross-validation training. The best model of each fold is saved as `checkpoint_fold_1.pth` ... `checkpoint_fold_5.pth`.
- `<Dataset>_<Model>_Baseline_Test_Age_Groups_MAE_CS.py`: evaluates all 5 checkpoints on the test set and reports MAE and CS (error ≤ 5 years), overall and per age group (minors 0–17, adults 18+), averaged over the 5 folds.

## Installation

- torch==2.5.1
- torchvision==0.20.1
- transformers==4.47.1
- timm
- warmup-scheduler
- scikit-learn==1.5.1
- Pillow==10.4.0
- numpy==1.26.4
- pandas==2.2.2

## Usage

1. Fill in the paths marked `# Put the correct path here` in each script:
   - Training: `dataset_path` and `checkpoint_dir`
   - Testing: `test_data_dir` and `checkpoint_dir` (the same folder used in training)
   - VGG16 and EfficientNet-B0 only: `weights_path`, the torchvision ImageNet weights file (`vgg16-397923af.pth` / `efficientnet_b0_rwightman-7f5810bc.pth`)
2. Keep the original dataset file names, because the age is read from them:
   FG-NET `001A02` (age after `A`), UTKFace `26_0_1_20170117170716257.jpg` (age first).
3. Train, then test, for example:
   ```bash
   python FGNET_ViT_Baseline_Train.py
   python FGNET_ViT_Baseline_Test_Age_Groups_MAE_CS.py
   ```

## Citation

If you use any of our codes in your research or find our work useful, please cite the following paper:

```bibtex
@article{tanveer2025comparative,
  author  = {Tanveer, Waqar and Fernández-Robles, Laura and Fidalgo, Eduardo and González-Castro, Víctor and Alegre, Enrique and Mirjalili, Milad},
  title   = {Comparative Analysis of CNNs and Vision Transformers for Age Estimation},
  journal = {Jornadas de Automática},
  year    = {2025},
  month   = {09},
  doi     = {10.17979/ja-cea.2025.46.12251}
}
```
