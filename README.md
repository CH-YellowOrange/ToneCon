# ToneCon: Closing the Skin-Tone Gap in Zero-Shot Dermatology Concept Recognition with a Few Balanced Labels

Official code for **ToneCon** (IEEE EMBC 2027, under review).

Vision-language dermatology models such as [MONET](https://huggingface.co/suinleelab/monet) score clinical concepts (erythema, scale, ulcer, ...) zero-shot, and these scores are used to explain diagnoses. ToneCon asks whether the concept scores are equally reliable across Fitzpatrick skin types, where the bias comes from, and how few labels are needed to remove it.

## Findings

Fitzpatrick17k + SkinCon (3,171 images, 48 concepts, 19 evaluable in every skin-tone group, 6 of them color concepts).

- **Zero-shot color concepts are worse on dark skin.** MONET mean AUROC: 79.1 (types I-II), 77.9 (III-IV), 73.8 (V-VI); gap -5.4 (p = 0.01). Hyperpigmentation -18.0, erythema -14.8.
- **The bias is in the image-text alignment, not in the image features.** A supervised probe on the same frozen features has no gap (+0.1; -0.4 without V-VI images in probe training).
- **Label-free fixes do not repair color concepts.** Prompts with skin-tone context raise mean AUROC by 3.0 to 3.3 points and narrow the gap of other concepts from -2.7 to -0.8, but leave the color gap unchanged. Erasing tone from the image embedding widens it to -7.3.
- **ToneCon**: a linear probe anchored on the zero-shot text direction, `w_c = a_c (t_c - t_0) + v_c` with only `v_c` regularized, trained on labels sampled in equal numbers from the three skin-tone groups. With 100 labels the color gap of MONET goes from -5.2 to -0.8 ± 1.8 and mean concept AUROC from 70.1 to 78.6.
- Balanced sampling matters more than the anchor for the gap (-0.8 vs. -2.2 with random sampling); the anchor adds 1.3 to 2.5 AUROC points when labels are few.
- **Downstream**: a concept bottleneck model on the 12,869 images without concept labels shows no significant change of the malignancy sensitivity gap, and loses 4.4 to 6.8 balanced-accuracy points against the black box.

## Repository structure

```
ToneCon/
├── C01_concept_bias.ipynb       # 1. where is the bias: zero-shot vs. supervised probes per skin-tone group
├── C02_label_free_fix.ipynb     # 2. label-free fixes: descriptors, tone-context prompts, text/image tone projection
├── C03_fewshot_budget.ipynb     # 3. ToneCon: anchored few-shot probes, label budget, balanced vs. random sampling
├── C04_downstream_cbm.ipynb     # 4. downstream concept bottleneck model
├── results/                     # generated: *_summary.txt, CSV, LaTeX tables (large .npz/.npy files are not tracked)
└── figures/                     # generated figures (PDF + PNG)
```

Run the notebooks in order. Each one writes `results/<name>_summary.txt` with all numbers reported in the paper.

## Requirements

```bash
conda create -n skin311 python=3.11 -y && conda activate skin311
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Tested on a single NVIDIA GTX 1080 Ti (11 GB). All probes are fitted on the GPU.

## Data and expected layout

No images or annotations are redistributed here. Request [Fitzpatrick17k](https://github.com/mattgroh/fitzpatrick17k) and [SkinCon](https://skincon-dataset.github.io/) from their authors, and download the encoders from Hugging Face.

```
skin/
├── dataset/                     # Fitzpatrick17k images and CSV, SkinCon CSV
├── models/                      # monet, clip-vit-large-patch14, dinov2-large
├── FairDerm/data/               # meta.csv, summary.json, skincon_concepts.csv, features/img_*.npy, features/concept_monet.npy
└── ToneCon/                     # this repository
```

The notebooks read the cleaned metadata, folds and frozen features from `../FairDerm/data`, which is produced by the data-preparation and feature-extraction notebooks of the [FairDerm](https://github.com/CH-YellowOrange/FairDerm) repository.

## Citation

```bibtex
@inproceedings{huang2027tonecon,
  title     = {ToneCon: Closing the Skin-Tone Gap in Zero-Shot Dermatology Concept Recognition with a Few Balanced Labels},
  author    = {Huang, Cheng and Li, Yanmei and Hao, Zongbo and Chen, Anlong and Wang, Xiangxiang and Fan, Manping and Yu, Yongbin and Lin, Mao},
  booktitle = {Under review},
  year      = {2027}
}
```

## License

Code is released for research use. The datasets and pretrained encoders keep their own licenses.
