//! Integrated keypoint-estimation model and training loop.
//!
//! Combines a DINOv3 backbone (plain or LoRA-adapted) with the keypoint
//! 2D head, defines the three-term loss (keypoint heatmap, center heatmap,
//! and offset regression), and drives end-to-end training on the Horse10
//! dataset via [`train_horse10`].

use std::{
    error::Error,
    path::{Path, PathBuf},
};

use crate::{
    datasets::{
        augmentation::AugmentationConfig,
        horse10::{Horse10Batch, Horse10BatcherConfig, Horse10Config, Horse10Item},
    },
    metrics::{image_plot_metric::ImagePlotMetric, keypoint2d_metrics::PCKMetric},
    models::{
        backbones::dinov3::{DINOv3, DINOv3Config, DINOv3Type},
        backbones::dinov3_lora_integrated::{DINOv3LoRA, DINOv3LoRAConfig},
        heads::keypoint2d_head::{Keypoint2DHead, Keypoint2DHeadConfig, Keypoint2DHeadOutput},
    },
    utils::remove_and_create_dir,
};

use burn::{
    data::{
        dataloader::DataLoaderBuilder,
        dataset::{
            Dataset,
            transform::{PartialDataset, ShuffledDataset},
        },
    },
    lr_scheduler::{
        LrScheduler,
        composed::{ComposedLrScheduler, ComposedLrSchedulerConfig},
        cosine::CosineAnnealingLrSchedulerConfig,
        linear::LinearLrSchedulerConfig,
    },
    optim::{AdamWConfig, Optimizer},
    prelude::*,
    record::{CompactRecorder, Recorder},
    tensor::backend::AutodiffBackend,
    train::{
        InferenceStep, Learner, SupervisedTraining, TrainOutput, TrainStep, metric::LossMetric,
    },
};
/// Configuration for the integrated keypoint-estimation model (backbone + head).
#[derive(Config, Debug)]
pub struct Keypoint2DModelConfig {
    pub dinov3_type: DINOv3Type,
    pub dino_v3_weights: Option<PathBuf>,
    pub head_weights: Option<PathBuf>,
    pub model_weights: Option<PathBuf>,
    #[config(default = false)]
    pub use_lora: bool,
    #[config(default = 8)]
    pub lora_rank: usize,
    #[config(default = 2.0)]
    pub lora_alpha_ratio: f32,
    #[config(default = 0.0)]
    pub lora_dropout: f32,
    #[config(default = 22)]
    pub n_keypoints: usize,
}

impl Keypoint2DModelConfig {
    /// Build the model, loading backbone weights (and optionally head or full-model weights).
    pub fn init<B: Backend>(&self, device: &B::Device) -> Keypoint2DModel<B> {
        let dinov3_parameters = self.dinov3_type.get_parameters::<B>(&device);

        // Create either regular DINOv3 or LoRA-enabled DINOv3 based on use_lora flag
        let (regular_backbone, lora_backbone) = if self.use_lora {
            // Create LoRA configuration
            let lora_config = crate::models::modules::lora::LoRAConfig {
                in_features: dinov3_parameters.d_model,
                out_features: dinov3_parameters.d_model,
                rank: self.lora_rank,
                alpha_ratio: self.lora_alpha_ratio,
                dropout: self.lora_dropout,
            };

            println!(
                "LoRA adapters enabled - using LoRA-integrated backbone with rank={}, alpha_ratio={}, dropout={}",
                self.lora_rank, self.lora_alpha_ratio, self.lora_dropout
            );

            // Create LoRA-enabled DINOv3 - all non-LoRA parameters are frozen
            let dinov3_lora_config = DINOv3LoRAConfig {
                dinov3_type: self.dinov3_type.clone(),
                patch_size: 16, // Same as default
                lora_config,
            };
            let mut lora_backbone = dinov3_lora_config.init(device);
            if let Some(p) = &self.dino_v3_weights {
                let _ = lora_backbone.load_weights(p);
            }

            // Return None for regular_backbone since we're using LoRA
            (None, Some(lora_backbone))
        } else {
            let mut backbone: DINOv3<B> = DINOv3Config::new(self.dinov3_type.clone()).init(device);
            if let Some(p) = &self.dino_v3_weights {
                let _ = backbone.load_weights(p);
            }
            let backbone = backbone.no_grad();
            (Some(backbone), None)
        };

        let mut head: Keypoint2DHead<B> = Keypoint2DHeadConfig::new(dinov3_parameters.d_model, self.n_keypoints)
            .init(device)
            .into();
        if let Some(p) = &self.head_weights {
            let recorder = CompactRecorder::new();
            head = head.load_file(p, &recorder, device).unwrap();
        }
        let mut model = Keypoint2DModel {
            regular_backbone,
            lora_backbone,
            head,
        };
        if let Some(p) = &self.model_weights {
            let recorder = CompactRecorder::new();
            model = model.load_file(p, &recorder, device).unwrap();
        }
        model
    }
}

/// Integrated model: a DINOv3 backbone (plain or LoRA) followed by the keypoint 2D head.
#[derive(Module, Debug)]
pub struct Keypoint2DModel<B: Backend> {
    pub(crate) regular_backbone: Option<DINOv3<B>>,
    pub(crate) lora_backbone: Option<DINOv3LoRA<B>>,
    pub(crate) head: Keypoint2DHead<B>,
}

impl<B: Backend> Keypoint2DModel<B> {
    pub fn inference(
        &self,
        image_file: &Path,
        device: &B::Device,
    ) -> Result<Tensor<B, 4>, Box<dyn Error>> {
        let backbone_output = if let Some(lora_backbone) = &self.lora_backbone {
            lora_backbone.inference(image_file, device)
        } else if let Some(regular_backbone) = &self.regular_backbone {
            regular_backbone.inference(image_file, device)
        } else {
            return Err("No backbone available".into());
        };
        let output = self.head.forward(backbone_output);
        Ok(output)
    }

    pub fn forward(&self, batch: Tensor<B, 4>) -> Tensor<B, 4> {
        let backbone_output = if let Some(lora_backbone) = &self.lora_backbone {
            lora_backbone.forward(batch)
        } else if let Some(regular_backbone) = &self.regular_backbone {
            regular_backbone.forward(batch)
        } else {
            panic!("No backbone available");
        };
        let output = self.head.forward(backbone_output);
        output
    }

    /// Run forward pass and return both heatmaps and backbone patch tokens.
    ///
    /// The patch tokens have shape [batch, h_patches, w_patches, d_model] and are
    /// available for future feature-based refinement.
    pub fn forward_with_features(&self, batch: Tensor<B, 4>) -> (Tensor<B, 4>, Tensor<B, 4>) {
        let backbone_output = if let Some(lora_backbone) = &self.lora_backbone {
            lora_backbone.forward(batch)
        } else if let Some(regular_backbone) = &self.regular_backbone {
            regular_backbone.forward(batch)
        } else {
            panic!("No backbone available");
        };
        let patch_tokens = backbone_output.patch_tokens.clone();
        let output = self.head.forward(backbone_output);
        (output, patch_tokens)
    }
}

impl<B: AutodiffBackend> TrainStep for Keypoint2DModel<B> {
    type Input = Horse10Batch<B>;
    type Output = Keypoint2DHeadOutput<B>;

    fn step(&self, batch: Self::Input) -> burn::train::TrainOutput<Self::Output> {
        let output = self.forward(batch.images.clone());

        // Split model output into keypoint heatmaps, center heatmap, and offsets
        let n_kp = output.shape()[1] - crate::models::heads::keypoint2d_head::extra_channels(0);
        let (kp_pred, center_pred, offset_pred) =
            crate::models::heads::keypoint2d_head::split_model_output(output.clone(), n_kp);

        // Foreground-weighted MSE for keypoint heatmaps.
        let fg_mask = batch.heatmaps.clone().greater_elem(0.3).float();
        let bg_mask = batch.heatmaps.clone().lower_equal_elem(0.3).float();
        let kp_sq_diff = (kp_pred.clone() - batch.heatmaps.clone()).powf_scalar(2.0);
        let fg_count = fg_mask.clone().sum().clamp_min(1.0);
        let bg_count = bg_mask.clone().sum().clamp_min(1.0);
        let kp_fg_loss = (kp_sq_diff.clone() * fg_mask).sum() / fg_count;
        let kp_bg_loss = (kp_sq_diff * bg_mask).sum() / bg_count;
        let kp_loss = kp_fg_loss + kp_bg_loss.mul_scalar(0.1f32);

        // Center heatmap loss: foreground-weighted MSE (same approach as keypoint heatmaps)
        let center_fg_mask = batch.center_heatmaps.clone().greater_elem(0.3).float();
        let center_bg_mask = batch.center_heatmaps.clone().lower_equal_elem(0.3).float();
        let center_sq_diff = (center_pred.clone() - batch.center_heatmaps.clone()).powf_scalar(2.0);
        let center_fg_count = center_fg_mask.clone().sum().clamp_min(1.0);
        let center_bg_count = center_bg_mask.clone().sum().clamp_min(1.0);
        let center_fg_loss = (center_sq_diff.clone() * center_fg_mask).sum() / center_fg_count;
        let center_bg_loss = (center_sq_diff * center_bg_mask).sum() / center_bg_count;
        let center_loss = center_fg_loss + center_bg_loss.mul_scalar(0.1f32);

        // Offset loss: weighted L1 on shared 2-channel normalized offsets (keypoint->center direction).
        // offset_weights is [B, 1, H, W]; expand to [B, 2, H, W] to match offset channels.
        let offset_weight_2 = Tensor::cat(
            vec![batch.offset_weights.clone(), batch.offset_weights.clone()],
            1,
        );
        let offset_diff = (offset_pred.clone() - batch.offset_maps.clone()).abs();
        let offset_weighted = offset_diff * offset_weight_2.clone();
        let weight_sum = offset_weight_2.sum().clamp_min(1.0);
        let offset_loss = offset_weighted.sum() / weight_sum;

        // Weighted total loss: keypoint heatmap + center heatmap + offset
        let loss = kp_loss + center_loss + offset_loss.mul_scalar(0.3f32);

        TrainOutput::new(
            self,
            loss.backward(),
            Keypoint2DHeadOutput {
                output: output,
                loss: loss,
                targets: batch.heatmaps,
                center_targets: batch.center_heatmaps,
                offset_targets: batch.offset_maps,
                images: Some(batch.images),
                pose_2d: Some(batch.pose_2d),
            },
        )
    }
}

impl<B: Backend> InferenceStep for Keypoint2DModel<B> {
    type Input = Horse10Batch<B>;
    type Output = Keypoint2DHeadOutput<B>;

    fn step(&self, batch: Self::Input) -> Self::Output {
        let output = self.forward(batch.images.clone());

        // Split model output into keypoint heatmaps, center heatmap, and offsets
        let n_kp = output.shape()[1] - crate::models::heads::keypoint2d_head::extra_channels(0);
        let (kp_pred, center_pred, offset_pred) =
            crate::models::heads::keypoint2d_head::split_model_output(output.clone(), n_kp);

        // Foreground-weighted MSE (matches training loss)
        let fg_mask = batch.heatmaps.clone().greater_elem(0.3).float();
        let bg_mask = batch.heatmaps.clone().lower_equal_elem(0.3).float();
        let kp_sq_diff = (kp_pred.clone() - batch.heatmaps.clone()).powf_scalar(2.0);
        let fg_count = fg_mask.clone().sum().clamp_min(1.0);
        let bg_count = bg_mask.clone().sum().clamp_min(1.0);
        let kp_fg_loss = (kp_sq_diff.clone() * fg_mask).sum() / fg_count;
        let kp_bg_loss = (kp_sq_diff * bg_mask).sum() / bg_count;
        let kp_loss = kp_fg_loss + kp_bg_loss.mul_scalar(0.1f32);

        // Center heatmap loss (matches training loss)
        let center_fg_mask = batch.center_heatmaps.clone().greater_elem(0.3).float();
        let center_bg_mask = batch.center_heatmaps.clone().lower_equal_elem(0.3).float();
        let center_sq_diff = (center_pred.clone() - batch.center_heatmaps.clone()).powf_scalar(2.0);
        let center_fg_count = center_fg_mask.clone().sum().clamp_min(1.0);
        let center_bg_count = center_bg_mask.clone().sum().clamp_min(1.0);
        let center_fg_loss = (center_sq_diff.clone() * center_fg_mask).sum() / center_fg_count;
        let center_bg_loss = (center_sq_diff * center_bg_mask).sum() / center_bg_count;
        let center_loss = center_fg_loss + center_bg_loss.mul_scalar(0.1f32);

        // Offset loss: weighted L1 on shared 2-channel normalized offsets (matches training loss)
        let offset_weight_2 = Tensor::cat(
            vec![batch.offset_weights.clone(), batch.offset_weights.clone()],
            1,
        );
        let offset_diff = (offset_pred.clone() - batch.offset_maps.clone()).abs();
        let offset_weighted = offset_diff * offset_weight_2.clone();
        let weight_sum = offset_weight_2.sum().clamp_min(1.0);
        let offset_loss = offset_weighted.sum() / weight_sum;

        let loss = kp_loss + center_loss + offset_loss.mul_scalar(0.3f32);

        Keypoint2DHeadOutput {
            output: output,
            loss: loss,
            targets: batch.heatmaps,
            center_targets: batch.center_heatmaps,
            offset_targets: batch.offset_maps,
            images: Some(batch.images),
            pose_2d: Some(batch.pose_2d),
        }
    }
}

/// Top-level training configuration for the Horse10 keypoint task.
#[derive(Config, Debug)]
pub struct TrainingConfigHorse10 {
    pub(crate) model: Keypoint2DModelConfig,
    pub(crate) optimizer: AdamWConfig,
    pub(crate) dataset: Horse10Config,
    pub(crate) batcher: Horse10BatcherConfig,
    pub(crate) num_epochs: usize,
    pub(crate) batch_size: usize,
    pub(crate) pck_metric_threshold: usize,
    #[config(default = 0)]
    pub(crate) num_worker: usize,
    #[config(default = 42)]
    pub(crate) seed: u64,
    #[config(default = 1.0e-3)]
    pub(crate) learning_rate: f64,
    #[config(default = 200)]
    pub(crate) image_plot_interval: usize,
    #[config(default = 0.5)]
    pub(crate) confidence_threshold: f32,
    #[config(default = 0.5)]
    pub(crate) center_threshold: f32,
    pub(crate) augmentation: AugmentationConfig,
    pub(crate) optimizer_state: Option<PathBuf>,
    pub(crate) lr_scheduler_state: Option<PathBuf>,
    pub(crate) resume_epoch: Option<usize>,
}

/// Run end-to-end training on the Horse10 dataset.
///
/// Builds the model, optimizer, LR scheduler, dataloaders, and metrics from
/// `config`, then trains for the configured number of epochs, periodically
/// saving checkpoints and visualization plots to `artifact_dir`.
pub fn train_horse10<B: AutodiffBackend>(
    artifact_dir: &Path,
    config: TrainingConfigHorse10,
    device: B::Device,
) {
    if config.resume_epoch.is_none() {
        remove_and_create_dir(artifact_dir);
    }
    config
        .save(artifact_dir.join("config.json"))
        .expect("Training config could not be saved!");
    B::seed(&device, config.seed);
    let recorder = CompactRecorder::new();
    let batcher = config.batcher.init();
    let mut dataset = config.dataset.init();
    let dataset_length = dataset.len();

    // Enable augmentation for training, disable for validation
    if config.augmentation.enabled {
        use crate::datasets::augmentation::Augmentor;
        use std::sync::{Arc, Mutex};
        let aug = Augmentor::new(config.augmentation.clone(), config.seed);
        dataset.augmentor = Some(Arc::new(Mutex::new(aug)));
    }

    let shuffled_dataset_train = ShuffledDataset::new(dataset.clone(), config.seed);

    // Disable augmentation for validation
    dataset.augmentor = None;
    let shuffled_dataset_val = ShuffledDataset::new(dataset, config.seed);
    let dataset_train = PartialDataset::new(shuffled_dataset_train, 0, dataset_length * 8 / 10);
    let dataset_val = PartialDataset::new(
        shuffled_dataset_val,
        dataset_length * 8 / 10,
        dataset_length,
    );
    let dataloader_train =
        DataLoaderBuilder::<B, Horse10Item, Horse10Batch<B>>::new(batcher.clone())
            .batch_size(config.batch_size)
            .shuffle(config.seed)
            .num_workers(config.num_worker)
            .build(dataset_train);
    let dataloader_val =
        DataLoaderBuilder::<B::InnerBackend, Horse10Item, Horse10Batch<B::InnerBackend>>::new(
            batcher.clone(),
        )
        .batch_size(config.batch_size)
        .shuffle(config.seed)
        .num_workers(config.num_worker)
        .build(dataset_val);

    let lr_num_iters = ((dataloader_train.num_items() + config.batch_size - 1) / config.batch_size) * config.num_epochs;
    let warmup_iters = (lr_num_iters / 20).max(1); // 5% warmup
    let mut training = SupervisedTraining::new(artifact_dir, dataloader_train, dataloader_val)
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .metric_valid_numeric(PCKMetric::new(config.pck_metric_threshold, config.batcher.image_height_width.0))
        .metric_train(ImagePlotMetric::with_thresholds(
            config.image_plot_interval,
            artifact_dir.to_path_buf(),
            "train",
            0.5,
            config.confidence_threshold,
            config.center_threshold,
        ))
        .metric_valid(ImagePlotMetric::with_thresholds(
            config.image_plot_interval,
            artifact_dir.to_path_buf(),
            "val",
            0.5,
            config.confidence_threshold,
            config.center_threshold,
        ))
        .with_file_checkpointer(recorder.clone())
        .num_epochs(config.num_epochs)
        .summary();
    if let Some(e) = config.resume_epoch {
        training = training.checkpoint(e);
    }

    let model = config.model.init::<B>(&device);
    let mut optimizer = config.optimizer.init::<B, Keypoint2DModel<B>>();
    if let Some(p) = config.optimizer_state {
        optimizer = optimizer.load_record(recorder.clone().load(p, &device).unwrap());
    }
    let mut lr_scheduler = ComposedLrSchedulerConfig::new()
        .linear(LinearLrSchedulerConfig::new(
            config.learning_rate * 0.01,
            config.learning_rate,
            warmup_iters,
        ))
        .cosine(
            CosineAnnealingLrSchedulerConfig::new(1.0, lr_num_iters)
                .with_min_lr(0.1),
        )
        .init()
        .unwrap();
    if let Some(p) = config.lr_scheduler_state {
        let record: <ComposedLrScheduler as LrScheduler>::Record<B> =
            <CompactRecorder as Recorder<B>>::load(&recorder, p, &device).unwrap();
        lr_scheduler = lr_scheduler.load_record::<B>(record);
    }
    let result = training.launch(Learner::new(model, optimizer, lr_scheduler));

    result
        .model
        .save_file(artifact_dir.join("model"), &recorder)
        .expect("Trained model could not be saved!");
}
