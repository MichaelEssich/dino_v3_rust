# DINO v3 Horse Pose Estimation

This project is a side project I started to learn Rust and to explore whether
Rust is a practical fit for deployable, maintainable machine-learning
workloads. Python dominates ML research, but shipping a Python model to
production tends to be painful: large dependency trees, slow cold starts, a
fragrant mix of pip/conda/poetry..., and environments that silently break when a
single transitive dependency moves. Rust compiles to a single binary, has no
runtime to ship (except in case of using libtorch), and is noticeably faster and
lighter on memory. The trade-off
is a younger and less complete ML ecosystem, which is exactly what this project
sets out to evaluate.

The goal is bottom-up, multi-subject **horse pose estimation** on the
[Horse10](https://www.nature.com/articles/s41597-024-01933-2) dataset: a frozen
[DINOv3](https://github.com/facebookresearch/dino-v3) vision-transformer
backbone is fine-tuned with a lightweight keypoint head using
[LoRA](https://arxiv.org/abs/2106.09685) adapters, all implemented in Rust on
top of the [Burn](https://github.com/burn-rs/burn) framework.

## What it does

- Trains a keypoint head on top of a frozen DINOv3 backbone (ViTS through ViT7B
  variants), optionally (but improves performance and therefore recommend) with
  LoRA so only few parameters are trainable.
- Predicts 22 keypoint heatmaps, a center heatmap, and 2 shared
  keypoint-to-center offset maps at 1/4 input resolution.
- Groups keypoints into subjects at inference time using a hybrid pipeline
  inspired by DEKR: detect center peaks from a center heatmap, then assign
  each detected keypoint to the nearest center by reading a shared
  keypoint-to-center offset. Unlike DEKR, which regresses center-to-keypoint
  offsets at center pixels, this project predicts the reverse direction
  (keypoint-to-center) using 2 shared offset channels, so each detected
  keypoint votes for its subject's center. This seems to generalize better in
  the context of this project (horse10 is single-subject, copy-pase augmentation
  is used to simulate two subjects).
- Runs on still images, video files (via FFmpeg), or as a small HTTP service (latter not tested yet).

## Project layout

```
src/
├── main.rs                 # CLI: train, inference, serve
├── lib.rs
├── utils.rs                # Image/tensor conversions, helpers
├── serve.rs                # axum HTTP inference server
├── models/
│   ├── backbones/           # DINOv3 backbone (plain + LoRA)
│   ├── heads/               # Keypoint head + multi-subject inference
│   ├── modules/             # LoRA, RoPE, self-attention, FFN
│   ├── keypoint2d_model.rs  # Integrated model + training loop
│   └── inference.rs         # Image/video inference
├── datasets/               # Horse10 loader + augmentation
└── metrics/                 # PCK + visualization
```

## Requirements

- Rust toolchain (2024 edition)
- For the LibTorch backend: a LibTorch installation matching `burn`'s `tch`
  feature (CUDA optional; see [burn-tch](https://github.com/tracel-ai/burn/tree/v0.21.0/crates/burn-tch)).
- For the Vulkan backend: a Vulkan-capable GPU and drivers.
- For video inference (enabled by the default `video` feature): FFmpeg
  development libraries (`ffmpeg-devel` on Fedora, `libavcodec-dev` and friends
  on Debian) plus `libclang` for bindgen. Build without video support with
  `--no-default-features` if you do not need it.
- Pre-trained DINOv3 weights in safetensors format (see below).

## DINOv3 weights

This project does not redistribute Meta's DINOv3 backbone weights. Download
them from the [DINOv3 collection on Hugging Face](https://huggingface.co/collections/facebook/dinov3).

The main focus of development and the best-tested checkpoint is
[`dinov3-vits16plus-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vits16plus-pretrain-lvd1689m).
The DINOv3 weights are distributed by Meta under the separate DINOv3 License;
their terms (including any restrictions on commercial use) apply to the
weights independently of the MIT license on this repository's code.

## Usage

Train with LoRA on the Horse10 dataset (LibTorch, CUDA):

```bash
cargo run --release -- train --dataset-path /path/to/horse10 \
    --use-lora --lora-rank 8 --lora-alpha-ratio 2.0 \
    --batch-size 8 --lr 1e-3 --epochs 50 \
    --backbone-weights ./DINOv3-ViTSPlus/model.safetensors
```

Single-image inference:

```bash
cargo run --release -- inference --checkpoint ./logs/model.mpk \
    --use-lora --lora-rank 8 --lora-alpha-ratio 2.0 \
    --input horse.jpg --output annotated.png \
    --backbone-weights ./DINOv3-ViTSPlus/model.safetensors
```

Video inference (output is H.264/yuv420p, preserving source resolution and FPS):

```bash
cargo run --release -- inference --checkpoint ./logs/model.mpk \
    --use-lora --lora-rank 8 --lora-alpha-ratio 2.0 \
    --input horses.mp4 --output annotated.mp4 \
    --backbone-weights ./DINOv3-ViTSPlus/model.safetensors
```

HTTP inference server:

```bash
cargo run --release -- serve --checkpoint ./logs/model.mpk \
    --use-lora --lora-rank 8 --lora-alpha-ratio 2.0 \
    --backbone-weights ./DINOv3-ViTSPlus/model.safetensors \
    --port 8080

curl -X POST --data-binary @horse.jpg http://127.0.0.1:8080/infer -o annotated.png
```

Run the test suite:

```bash
cargo test --release --lib
```

Use `cargo run --release -- train --help`, `-- inference --help`, or `-- serve --help`
for the full set of options.

## Sample predictions

A few example outputs are included in `sample_preds/`.

| File | Source |
|------|--------|
| `multi_subject_pred.jpg` ![multi_subject_pred.jpg](./sample_preds/multi_subject_pred.jpg)| [horserookie.com](https://horserookie.com/wp-content/uploads/2023/05/412-Foals-Canva.jpg) |
| `20201128_ID_1_0007_Miqus_46_23350_pred.mp4` ![20201128_ID_1_0007_Miqus_46_23350_pred.mp4](./sample_preds/20201128_ID_1_0007_Miqus_46_23350_pred.mp4) | [Harvard Dataverse PFERD dataset](https://dataverse.harvard.edu/file.xhtml?fileId=7425095&version=1.1) |
| `20201128_ID_1_0007_Miqus_64_23414_pred.mp4` ![20201128_ID_1_0007_Miqus_64_23414_pred.mp4](./sample_preds/20201128_ID_1_0007_Miqus_64_23414_pred.mp4) | [Harvard Dataverse PFERD dataset](https://dataverse.harvard.edu/file.xhtml?fileId=7425102&version=1.1) |

The multi-subject image shows the model grouping two (and a half) horses into separate
poses despite being trained on single-subject data with copy-paste augmentation.
The videos show per-frame inference on real-world footage from the
[PFERD dataset](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/2EXONE&version=1.1).

## Training metrics

The plots below show mean loss and validation PCK per epoch over a 200-epoch
LoRA training run on Horse10. PCK is validation-only in this project.

| Setting | Value |
|---------|-------|
| Backbone | DINOv3 ViTSPlus (frozen) |
| LoRA rank / alpha ratio | 8 / 2.0 |
| Batch size | 32 |
| Learning rate | 1e-3 (AdamW, cosine + 5% warmup) |
| Image size | 512x512 |
| Epochs | 200 |
| Augmentation | Flip, scale, rotation, brightness/contrast, copy-paste (p=0.5) |

<details>
<summary>Full config.json</summary>

```json
{
  "model": {
    "dinov3_type": "DINOv3ViTSPlus",
    "dino_v3_weights": "./model.safetensors",
    "head_weights": null,
    "model_weights": null,
    "use_lora": true,
    "lora_rank": 8,
    "lora_alpha_ratio": 2.0,
    "lora_dropout": 0.0,
    "n_keypoints": 22
  },
  "optimizer": {
    "grad_clipping": null,
    "beta_1": 0.9,
    "beta_2": 0.999,
    "epsilon": 0.00001,
    "weight_decay": 0.0001,
    "cautious_weight_decay": false,
    "amsgrad": false
  },
  "dataset": {
    "dataset_path": "./horse10",
    "image_height_width": [512, 512]
  },
  "batcher": {
    "image_height_width": [512, 512]
  },
  "num_epochs": 200,
  "batch_size": 32,
  "pck_metric_threshold": 5,
  "augmentation": {
    "enabled": true,
    "horizontal_flip_prob": 0.5,
    "brightness_range": 0.2,
    "contrast_range": 0.2,
    "scale_range": 0.1,
    "rotation_range": 10.0,
    "copy_paste_prob": 0.5,
    "copy_paste_scale_min": 0.4,
    "copy_paste_scale_max": 0.7
  },
  "optimizer_state": null,
  "lr_scheduler_state": null,
  "resume_epoch": null,
  "num_worker": 0,
  "seed": 42,
  "learning_rate": 0.001,
  "image_plot_interval": 20,
  "confidence_threshold": 0.5,
  "center_threshold": 0.5
}
```

</details>

![Training and Validation Loss](./sample_preds/loss_plot.png)

![Validation PCK](./sample_preds/pck_plot.png)

## Notes

- The Horse10 dataset used for training is available at:
  [https://huggingface.co/datasets/mwmathis/Horse-30](https://huggingface.co/datasets/mwmathis/Horse-30)
- The `glibc_compat.S` shim pins a few libm symbols to `GLIBC_2.2.5` so binaries
  built on a recent glibc stay runnable on older systems. It is harmless when
  unused and can be deleted if you only run locally.

### On Horse10 and generalization

The Horse10 dataset is not ideal for training a production-grade horse pose
estimator. It contains a limited number of subjects and poses, and
out-of-domain accuracy drops significantly (e.g. head-down grazing poses or
unusual camera angles are poorly represented). Keypoints such as the nose and
eye are reliably detected within-domain but degrade noticeably on unseen
domains, and some poses (head toward ground) are rarely annotated correctly.

The goal of this project was not a perfect horse pose model, but rather to
test how well frozen DINOv3 features — fine-tuned with lightweight LoRA
adapters — generalize to a downstream keypoint task, and whether the bottom-up
multi-subject pipeline can work at all when trained on single-subject data
alone. To that end, copy-paste augmentation pastes a scaled second horse onto
training images, giving the model multi-subject exposure without requiring
labeled multi-subject data. In practice, the keypoint-to-center offset
direction (2 shared channels) generalized better to multi-subject inference
than the center-to-keypoint direction used by DEKR, because each detected
keypoint independently votes for its subject's center rather than relying on
the center pixel to regress all keypoints.

## On AI assistance

Large language models were used to support parts of this project, including
drafting documentation, writing the HTTP inference server (which is not yet tested),
and refactoring/cleanup. The DINOv3 backbone, keypoint model,
and training loop were designed and written by hand and in parts refactored
with AI assistance.

## References

This project builds on the following work:

- **DINOv3** — Simeoni et al., 2025. Vision-transformer backbone (frozen,
  optionally fine-tuned with LoRA). [arXiv:2508.10104](https://arxiv.org/abs/2508.10104)
- **DEKR** — Geng et al., CVPR 2021. Bottom-up pose estimation via center
  heatmap detection and offset regression. This project adapts the center +
  offset concept but reverses the offset direction (keypoint-to-center
  instead of center-to-keypoint) and uses 2 shared channels instead of
  per-keypoint offsets.
  [arXiv:2104.02300](https://arxiv.org/abs/2104.02300)
- **ViTPose** — Xu et al., NeurIPS 2022. ViT-based pose estimation
  conventions adopted here, e.g., 1/4-resolution heatmap output.
  [arXiv:2204.12484](https://arxiv.org/abs/2204.12484)
- **LoRA** — Hu et al., 2021. Low-rank adaptation for efficient
  fine-tuning of the frozen backbone.
  [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- **Horse10** — the animal pose dataset used for training and evaluation.
  [https://huggingface.co/datasets/mwmathis/Horse-30](https://huggingface.co/datasets/mwmathis/Horse-30)
- **Burn 0.21.0** — the Rust deep-learning framework used for the implementation.
  [https://github.com/tracel-ai/burn](https://github.com/tracel-ai/burn)
