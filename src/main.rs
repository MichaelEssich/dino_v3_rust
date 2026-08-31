//! Command-line entry point.
//!
//! Provides three subcommands:
//! - `train`: fine-tune a DINOv3 backbone with a keypoint head on the Horse10
//!   dataset (optionally with LoRA adapters).
//! - `inference`: run pose estimation on a single image or a video file.
//! - `serve`: start an HTTP inference server.

use burn::{
    backend::{Autodiff, LibTorch, Vulkan},
    optim::AdamWConfig,
};
use clap::{Parser, Subcommand, ValueEnum};
use dino_v3::{
    datasets::{
        augmentation::AugmentationConfig,
        horse10::{Horse10BatcherConfig, Horse10Config},
    },
    models::{
        backbones::dinov3::DINOv3Type,
        inference,
        keypoint2d_model::{self, Keypoint2DModelConfig, TrainingConfigHorse10},
    },
    serve,
};
use std::path::{Path, PathBuf};

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, ValueEnum)]
enum ModelType {
    #[value(name = "vit-s")]
    ViTS,
    #[value(name = "vit-splus")]
    ViTSPlus,
    #[value(name = "vit-b")]
    ViTB,
    #[value(name = "vit-l")]
    ViTL,
    #[value(name = "vit-hplus")]
    ViTHPlus,
    #[value(name = "vit-7b")]
    ViT7B,
}

impl ModelType {
    fn to_dinov3_type(&self) -> DINOv3Type {
        match self {
            ModelType::ViTS => DINOv3Type::DINOv3ViTS,
            ModelType::ViTSPlus => DINOv3Type::DINOv3ViTSPlus,
            ModelType::ViTB => DINOv3Type::DINOv3ViTB,
            ModelType::ViTL => DINOv3Type::DINOv3ViTL,
            ModelType::ViTHPlus => DINOv3Type::DINOv3ViTHPlus,
            ModelType::ViT7B => DINOv3Type::DINOv3ViT7B,
        }
    }
}

#[derive(Clone, ValueEnum)]
enum BackendType {
    LibTorch,
    Vulkan,
}

#[derive(Clone, ValueEnum)]
enum Device {
    CPU,
    CUDA,
}

#[derive(Subcommand)]
enum Commands {
    #[command(about = "Run training")]
    Train {
        #[arg(long, help = "Horse10 dataset path")]
        dataset_path: String,

        #[arg(short, long, help = "Number of epochs", default_value_t = 50)]
        epochs: usize,

        #[arg(short, long, help = "Batch size", default_value_t = 8)]
        batch_size: usize,

        #[arg(long, help = "Pixel threshold for PCK metric", default_value_t = 5)]
        pck_threshold: usize,

        #[arg(long, help = "Resize images to this size", default_value_t = 512)]
        image_size: usize,

        #[arg(long, help = "Image plot interval", default_value_t = 200)]
        plot_interval: usize,

        #[arg(long, help = "Number of workers for dataloader", default_value_t = 0)]
        num_workers: usize,

        #[arg(long, help = "Log dir (will be deleted if it already exits)", default_value_t = "./logs".to_string())]
        log_dir: String,

        #[arg(long, help = "Backbone weights")]
        backbone_weights: PathBuf,

        #[arg(long, help = "Head weights to resume training")]
        head_weights: Option<PathBuf>,

        #[arg(long, conflicts_with_all=["backbone_weights", "head_weights"], help = "Model (head and backbone) weights to resume training")]
        model_weights: Option<PathBuf>,

        #[arg(long, help = "Optimizer state to resume training")]
        optimizer_state: Option<PathBuf>,

        #[arg(long, help = "LR scheduler state to resume training")]
        lr_scheduler_state: Option<PathBuf>,

        #[arg(long, help = "Epoch to resume from")]
        resume_epoch: Option<usize>,

        #[arg(long = "lr", help = "Learning rate", default_value_t = 1.0e-3)]
        lr: f64,

        #[arg(long, help = "Device to use (LibTorch only; Vulkan uses best available)", value_enum, default_value_t = Device::CUDA)]
        device: Device,

        #[arg(long, help = "CUDA/GPU device number (LibTorch only; Vulkan uses best available)", default_value_t = 0)]
        device_number: usize,

        #[arg(long, help = "Backend to use", value_enum, default_value_t = BackendType::LibTorch)]
        backend: BackendType,

        #[arg(long, help = "DINOv3 model variant", value_enum, default_value_t = ModelType::ViTSPlus)]
        model: ModelType,

        #[arg(long, help = "Seed", default_value_t = 42)]
        seed: usize,

        #[arg(
            long,
            help = "Enable LoRA adapters for training"
        )]
        use_lora: bool,

        #[arg(long, help = "LoRA rank", default_value_t = 8)]
        lora_rank: usize,

        #[arg(long, help = "LoRA alpha ratio (effective scaling = alpha_ratio)", default_value_t = 2.0)]
        lora_alpha_ratio: f32,

        #[arg(long, help = "LoRA dropout", default_value_t = 0.0)]
        lora_dropout: f32,

        #[arg(long, help = "Confidence threshold for keypoint visualization", default_value_t = 0.5)]
        confidence_threshold: f32,

        #[arg(long, help = "Center heatmap threshold for subject detection (training visualization)", default_value_t = 0.5)]
        center_threshold: f32,

        #[arg(long, help = "Disable data augmentation (enabled by default for training)")]
        no_augmentation: bool,

        #[arg(long, help = "Horizontal flip probability", default_value_t = 0.5)]
        aug_flip_prob: f32,

        #[arg(long, help = "Brightness jitter range [0, 1]", default_value_t = 0.2)]
        aug_brightness: f32,

        #[arg(long, help = "Contrast jitter range [0, 1]", default_value_t = 0.2)]
        aug_contrast: f32,

        #[arg(long, help = "Scale jitter range [0, 1]", default_value_t = 0.1)]
        aug_scale: f32,

        #[arg(long, help = "Rotation range in degrees", default_value_t = 10.0)]
        aug_rotation: f32,

        #[arg(long, help = "Probability of copy-pasting a second subject for multi-subject training", default_value_t = 0.5)]
        copy_paste_prob: f32,

        #[arg(long, help = "Minimum scale for pasted subject (fraction of image size)", default_value_t = 0.4)]
        copy_paste_scale_min: f32,

        #[arg(long, help = "Maximum scale for pasted subject (fraction of image size)", default_value_t = 0.7)]
        copy_paste_scale_max: f32,
    },
    #[command(about = "Run inference on a single image or video")]
    Inference {
        #[arg(long, help = "Model checkpoint file (.mpk)")]
        checkpoint: PathBuf,

        #[arg(long, help = "Input image or video path")]
        input: PathBuf,

        #[arg(long, help = "Output image or video path")]
        output: PathBuf,

        #[arg(long, help = "Image size for model input", default_value_t = 512)]
        image_size: usize,

        #[arg(long, help = "Backbone weights (safetensors). Optional if checkpoint contains all weights.")]
        backbone_weights: Option<PathBuf>,

        #[arg(long, help = "Device to use (LibTorch only; Vulkan uses best available)", value_enum, default_value_t = Device::CUDA)]
        device: Device,

        #[arg(long, help = "CUDA/GPU device number (LibTorch only; Vulkan uses best available)", default_value_t = 0)]
        device_number: usize,

        #[arg(long, help = "Backend to use", value_enum, default_value_t = BackendType::LibTorch)]
        backend: BackendType,

        #[arg(long, help = "DINOv3 model variant", value_enum, default_value_t = ModelType::ViTSPlus)]
        model: ModelType,

        #[arg(long, help = "Enable LoRA adapters (must match training)")]
        use_lora: bool,

        #[arg(long, help = "LoRA rank (must match training)", default_value_t = 8)]
        lora_rank: usize,

        #[arg(long, help = "LoRA alpha ratio (must match training)", default_value_t = 2.0)]
        lora_alpha_ratio: f32,

        #[arg(long, help = "Confidence threshold for keypoint detection", default_value_t = 0.5)]
        confidence_threshold: f32,

        #[arg(long, help = "Confidence threshold for center heatmap (subject detection)", default_value_t = 0.5)]
        center_threshold: f32,
    },
    #[command(about = "Start an HTTP inference server")]
    Serve {
        #[arg(long, help = "Model checkpoint file (.mpk)")]
        checkpoint: PathBuf,

        #[arg(long, help = "Backbone weights (safetensors). Optional if checkpoint contains all weights.")]
        backbone_weights: Option<PathBuf>,

        #[arg(long, help = "Image size for model input", default_value_t = 512)]
        image_size: usize,

        #[arg(long, help = "Backend to use", value_enum, default_value_t = BackendType::LibTorch)]
        backend: BackendType,

        #[arg(long, help = "DINOv3 model variant", value_enum, default_value_t = ModelType::ViTSPlus)]
        model: ModelType,

        #[arg(long, help = "Device to use (LibTorch only; Vulkan uses best available)", value_enum, default_value_t = Device::CUDA)]
        device: Device,

        #[arg(long, help = "CUDA/GPU device number (LibTorch only; Vulkan uses best available)", default_value_t = 0)]
        device_number: usize,

        #[arg(long, help = "Enable LoRA adapters (must match training)")]
        use_lora: bool,

        #[arg(long, help = "LoRA rank (must match training)", default_value_t = 8)]
        lora_rank: usize,

        #[arg(long, help = "LoRA alpha ratio (must match training)", default_value_t = 2.0)]
        lora_alpha_ratio: f32,

        #[arg(long, help = "Confidence threshold for keypoint detection", default_value_t = 0.5)]
        confidence_threshold: f32,

        #[arg(long, help = "Confidence threshold for center heatmap (subject detection)", default_value_t = 0.5)]
        center_threshold: f32,

        #[arg(long, help = "Server bind address", default_value_t = String::from("127.0.0.1"))]
        host: String,

        #[arg(long, help = "Server port", default_value_t = 8080)]
        port: u16,
    },
}

fn main() {
    let cli = Cli::parse();

    match cli.command {
        Commands::Train {
            dataset_path,
            epochs,
            batch_size,
            pck_threshold,
            image_size,
            plot_interval,
            num_workers,
            log_dir,
            backbone_weights,
            head_weights,
            model_weights,
            optimizer_state,
            lr_scheduler_state,
            resume_epoch,
            lr,
            device,
            device_number,
            backend,
            model,
            seed,
            use_lora,
            lora_rank,
            lora_alpha_ratio,
            lora_dropout,
            confidence_threshold,
            center_threshold,
            no_augmentation,
            aug_flip_prob,
            aug_brightness,
            aug_contrast,
            aug_scale,
            aug_rotation,
            copy_paste_prob,
            copy_paste_scale_min,
            copy_paste_scale_max,
        } => {
            let augmentation_config = AugmentationConfig::new()
                .with_enabled(!no_augmentation)
                .with_horizontal_flip_prob(aug_flip_prob)
                .with_brightness_range(aug_brightness)
                .with_contrast_range(aug_contrast)
                .with_scale_range(aug_scale)
                .with_rotation_range(aug_rotation)
                .with_copy_paste_prob(copy_paste_prob)
                .with_copy_paste_scale_min(copy_paste_scale_min)
                .with_copy_paste_scale_max(copy_paste_scale_max);

            let config = TrainingConfigHorse10::new(
                Keypoint2DModelConfig {
                    dinov3_type: model.to_dinov3_type(),
                    dino_v3_weights: backbone_weights.into(),
                    head_weights,
                    model_weights,
                    use_lora,
                    lora_rank,
                    lora_alpha_ratio,
                    lora_dropout,
                    n_keypoints: 22,
                },
                AdamWConfig::new(),
                Horse10Config::new(dataset_path.into(), (image_size, image_size)),
                Horse10BatcherConfig::new((image_size, image_size)),
                epochs,
                batch_size,
                pck_threshold,
                augmentation_config,
            )
            .with_image_plot_interval(plot_interval)
            .with_num_worker(num_workers)
            .with_seed(seed as u64)
            .with_learning_rate(lr)
            .with_optimizer_state(optimizer_state)
            .with_lr_scheduler_state(lr_scheduler_state)
            .with_resume_epoch(resume_epoch)
            .with_confidence_threshold(confidence_threshold)
            .with_center_threshold(center_threshold);

            match backend {
                BackendType::LibTorch => {
                    let device_ = match device {
                        Device::CPU => burn::backend::libtorch::LibTorchDevice::Cpu,
                        Device::CUDA => {
                            burn::backend::libtorch::LibTorchDevice::Cuda(device_number)
                        }
                    };
                    keypoint2d_model::train_horse10::<Autodiff<LibTorch>>(
                        Path::new(&log_dir),
                        config,
                        device_,
                    );
                }
                BackendType::Vulkan => {
                    // Vulkan always uses the best available device; --device and
                    // --device-number are ignored for this backend.
                    let device_ = burn::backend::wgpu::WgpuDevice::DefaultDevice;
                    keypoint2d_model::train_horse10::<Autodiff<Vulkan>>(
                        Path::new(&log_dir),
                        config,
                        device_,
                    );
                }
            }
        }
        Commands::Inference {
            checkpoint,
            input,
            output,
            image_size,
            backbone_weights,
            device,
            device_number,
            backend,
            model,
            use_lora,
            lora_rank,
            lora_alpha_ratio,
            confidence_threshold,
            center_threshold,
        } => {
            let dinov3_type = model.to_dinov3_type();
            let is_video = inference::is_video_file(&input);
            match backend {
                BackendType::LibTorch => {
                    let device_ = match device {
                        Device::CPU => burn::backend::libtorch::LibTorchDevice::Cpu,
                        Device::CUDA => {
                            burn::backend::libtorch::LibTorchDevice::Cuda(device_number)
                        }
                    };
                    if is_video {
                        inference::run_video_inference::<LibTorch>(
                            &checkpoint,
                            backbone_weights.as_deref(),
                            &input,
                            &output,
                            image_size,
                            dinov3_type,
                            use_lora,
                            lora_rank,
                            lora_alpha_ratio,
                            confidence_threshold,
                            center_threshold,
                            &device_,
                        )
                        .expect("Video inference failed");
                    } else {
                        inference::run_inference::<LibTorch>(
                            &checkpoint,
                            backbone_weights.as_deref(),
                            &input,
                            &output,
                            image_size,
                            dinov3_type,
                            use_lora,
                            lora_rank,
                            lora_alpha_ratio,
                            confidence_threshold,
                            center_threshold,
                            &device_,
                        )
                        .expect("Inference failed");
                    }
                }
                BackendType::Vulkan => {
                    // Vulkan always uses the best available device; --device and
                    // --device-number are ignored for this backend.
                    let device_ = burn::backend::wgpu::WgpuDevice::DefaultDevice;
                    if is_video {
                        inference::run_video_inference::<Vulkan>(
                            &checkpoint,
                            backbone_weights.as_deref(),
                            &input,
                            &output,
                            image_size,
                            dinov3_type,
                            use_lora,
                            lora_rank,
                            lora_alpha_ratio,
                            confidence_threshold,
                            center_threshold,
                            &device_,
                        )
                        .expect("Video inference failed");
                    } else {
                        inference::run_inference::<Vulkan>(
                            &checkpoint,
                            backbone_weights.as_deref(),
                            &input,
                            &output,
                            image_size,
                            dinov3_type,
                            use_lora,
                            lora_rank,
                            lora_alpha_ratio,
                            confidence_threshold,
                            center_threshold,
                            &device_,
                        )
                        .expect("Inference failed");
                    }
                }
            }
        }
        Commands::Serve {
            checkpoint,
            backbone_weights,
            image_size,
            backend,
            model,
            device,
            device_number,
            use_lora,
            lora_rank,
            lora_alpha_ratio,
            confidence_threshold,
            center_threshold,
            host,
            port,
        } => {
            let dinov3_type = model.to_dinov3_type();
            match backend {
                BackendType::LibTorch => {
                    let device_ = match device {
                        Device::CPU => burn::backend::libtorch::LibTorchDevice::Cpu,
                        Device::CUDA => {
                            burn::backend::libtorch::LibTorchDevice::Cuda(device_number)
                        }
                    };
                    serve::run_server::<LibTorch>(
                        &checkpoint,
                        backbone_weights.as_deref(),
                        image_size,
                        dinov3_type,
                        use_lora,
                        lora_rank,
                        lora_alpha_ratio,
                        confidence_threshold,
                        center_threshold,
                        &host,
                        port,
                        device_,
                    )
                    .expect("Server failed");
                }
                BackendType::Vulkan => {
                    // Vulkan always uses the best available device; --device and
                    // --device-number are ignored for this backend.
                    let device_ = burn::backend::wgpu::WgpuDevice::DefaultDevice;
                    serve::run_server::<Vulkan>(
                        &checkpoint,
                        backbone_weights.as_deref(),
                        image_size,
                        dinov3_type,
                        use_lora,
                        lora_rank,
                        lora_alpha_ratio,
                        confidence_threshold,
                        center_threshold,
                        &host,
                        port,
                        device_,
                    )
                    .expect("Server failed");
                }
            }
        }
    }
}
