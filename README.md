
# SMILE: Semantically-guided Multi-attribute Image and Layout Editing, ICCVW 2021.
## Official PyTorch Implementation 
### [[Paper :newspaper:](https://openaccess.thecvf.com/content/ICCV2021W/AIM/html/Romero_SMILE_Semantically-Guided_Multi-Attribute_Image_and_Layout_Editing_ICCVW_2021_paper.html)] &emsp; [[Video :video_camera:](https://youtu.be/KOMdKsJB1ys)] &emsp; [[Poster :scroll:](https://affromero.github.io/SMILE/resources/SMILE_POSTER.pdf)] &emsp; [[Slides :pushpin:](https://affromero.github.io/SMILE/resources/SMILE_slides.ppsx)]

<p align="left"><img width="99%" src="Figures/smile_teaser.png" /></p>

## :sparkles: Results
SMILE can manipulate a source image into an output image reflecting the attribute and style (e.g., eyeglasses, hat, hair, etc.) of a different person. More high-quality videos can be found in [this](https://twitter.com/affromero) link.

<p align="left"><img width="99%" src="Figures/video_teaser.gif" /></p>

Check the [project page](https://affromero.github.io/SMILE/) for additional visualizations.

## Overview of the method
<p align="left"><img width="99%" src="Figures/overview.png" /></p>

## Pretrained weights

The original ETH Polybox link returns HTTP 404. There is no verified
replacement download. If you saved the original files, restore them at the
paths below. Only load checkpoints from a source you trust.

```text
models/pretrained_models/
    smileSEM_G_ema.pth
    smileSEM_F_ema.pth
    smileSEM_S_ema.pth
    wing.ckpt
    smileSYN_256.pth
    attribute_rgb_male_female_eyeglasses_hair_bangs_earrings_hat.pth
metrics/
    segmentation_weights.pth
```

Run `bash download_weights.sh` to list missing files. The script only checks
that each file exists, is readable and has content. It leaves your archives
alone. PyTorch may also fetch the ResNet-18 backbone on first use.

## :zap: Demo

Run from the repository root with the original checkpoints and the packages
listed in `requirements.txt`. Demo mode reads the input and reference images
directly. It needs neither CelebA-HQ labels nor train and validation folders.

```bash
python main.py --GPU=NO_CUDA --FAN --EYEGLASSES --GENDER --EARRINGS --HAT --BANGS --HAIR --TRAIN_MASK --MOD --SPLIT_STYLE --mode=demo --ref_demo Figures/ffhq_teaser --rgb_demo Figures/teaser_input.png --pretrained_model models/pretrained_models/smileSEM
```

The arguments control the generated image.

- ```--FAN```: Remove all shortcuts in the upsampling residual blocks and add skip connections with the [adaptive wing based heatmap](https://arxiv.org/abs/1904.07399).
- ```--EYEGLASSES --GENDER --EARRINGS --HAT --BANGS --HAIR```: The selected attributes to manipulate.
- ```--TRAIN_MASK```: Use semantic maps instead of RGB.
- ```--MOD```: Use modulated convolutions.
- ```--SPLIT_STYLE```: Weight Gender with more dimensionality than the others.
- ```--ref_demo```: Folder with reference images. During demo an attribute classifier is going to extract every attribute to impose them on the ```--rgb_demo```. See teaser figure.

## Training on CelebA-HQ

`main.py --mode=train` starts the training loop in `train.py`. For example,
the following command selects the six demo attributes and 256 px masks.
It needs the FAN checkpoint (`models/pretrained_models/wing.ckpt`). Omit the
demo inputs and the demo checkpoint prefix when starting a new run.

```bash
python main.py --mode=train --FAN --EYEGLASSES --GENDER --EARRINGS --HAT \
    --BANGS --HAIR --TRAIN_MASK --MOD --SPLIT_STYLE
```

Prepare the following files from a dataset you have permission to use.
These examples use two synthetic names. On a case-sensitive filesystem
`CelebA_HQ` and `celeba_hq` are separate directories.

```text
data/CelebA_HQ/
    list_attr_celeba.txt
    celeba-256/a.jpg
    celeba-256/b.jpg
    celeba-mask-256/a.png
    celeba-mask-256/b.png
data/celeba_hq/
    train/male/a.jpg
    train/female/
    val/male/
    val/female/b.jpg
```

The loader reads the four split directories by filename. Links with the
same names as the images work. Put each filename in just one split. RGB
images and their matching PNG masks belong in the two size directories.
Each mask pixel holds a class ID from `MASK_LABELS` in
[`datasets/__init__.py`](datasets/__init__.py).

`list_attr_celeba.txt` starts with the image count and attribute names.
The six flags above use these columns, with one row per image.

```text
2
Male Eyeglasses Bald Bangs Wearing_Earrings Wearing_Hat
a.jpg 1 -1 1 -1 1 -1
b.jpg -1 1 -1 1 -1 1
```

If your HQ images use different names from the original CelebA annotations,
match the image IDs before writing the rows. Copying the labels in file order
can assign attributes to the wrong images. Validation, testing and `--EVAL`
also read the labels and split folders.

Run `python -m unittest discover -s tests` to exercise both loader paths
with synthetic data. The tests require no checkpoints.

## :earth_asia: Citation
If you find this work is useful for your research, please cite our paper:
```latex
@InProceedings{Romero_2021_ICCV,
    author    = {Romero, Andres and Van Gool, Luc and Timofte, Radu},
    title     = {SMILE: Semantically-Guided Multi-Attribute Image and Layout Editing},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV) Workshops},
    month     = {October},
    year      = {2021},
    pages     = {1924-1933}
}
```
