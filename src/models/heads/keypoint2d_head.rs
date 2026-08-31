//! Keypoint 2D head and bottom-up multi-subject pose estimation.
//!
//! The head upsamples backbone patch tokens to 1/4 input resolution and
//! predicts 25 channels: 22 keypoint heatmaps, 1 center heatmap, and 2
//! shared keypoint-to-center offset maps. Inference uses a hybrid
//! DEKR-style pipeline: detect center peaks, detect keypoint peaks, then
//! group keypoints to subjects by reading the shared offset at each
//! keypoint and assigning it to the nearest center peak.

use burn::{
    nn::{
        BatchNorm, BatchNormConfig, PaddingConfig2d,
        conv::{Conv2d, Conv2dConfig, ConvTranspose2d, ConvTranspose2dConfig},
    },
    prelude::*,
    tensor::{Transaction, activation::gelu, ops::PadMode},
    train::{
        ItemLazy,
        metric::{Adaptor, LossInput},
    },
};

use crate::{
    metrics::{
        image_plot_metric::{HORSE10_SKELETON, ImagePlotInput},
        keypoint2d_metrics::PCKInput,
    },
    models::backbones::dinov3::DINOv3Output,
};

use burn::backend::Flex;

/// Number of extra channels beyond keypoint heatmaps: 1 center heatmap + 2 shared offset (dx, dy).
/// The 2 offset channels are shared across all keypoint types — they predict the direction
/// from each pixel to the subject's center (keypoint→center), which is the same target
/// regardless of keypoint type. This is more parameter-efficient and generalizes better
/// than per-keypoint offset channels.
pub fn extra_channels(_n_keypoints: usize) -> usize {
    3
}

/// Configuration for the keypoint 2D head.
#[derive(Config, Debug)]
pub struct Keypoint2DHeadConfig {
    d_model: usize,
    n_keypoints: usize,
}

impl Keypoint2DHeadConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> Keypoint2DHead<B> {
        let mut channels = self.d_model;
        let up_conv_1 = ConvTranspose2dConfig::new([channels, 256], [3, 3])
            .with_stride([2, 2])
            .with_padding([1, 1])
            .with_padding_out([1, 1])
            .init(device);
        channels = 256;
        let batch_norm_1 = BatchNormConfig::new(channels).init::<B>(device);
        // 3x3 conv for spatial refinement between upsampling stages.
        // Helps the model differentiate nearby keypoints by mixing spatial features.
        let refine_conv = Conv2dConfig::new([channels, channels], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .init::<B>(device);
        let up_conv_2 = ConvTranspose2dConfig::new([channels, channels], [3, 3])
            .with_stride([2, 2])
            .with_padding([1, 1])
            .with_padding_out([1, 1])
            .init(device);
        // No BatchNorm on final upsampling stage (degrades heatmap regression).
        // GELU activation still applied after up_conv_2.
        let conv_out = Conv2dConfig::new([channels, self.n_keypoints + extra_channels(self.n_keypoints)], [1, 1])
            .with_stride([1, 1])
            .init::<B>(device);
        Keypoint2DHead {
            up_conv_1,
            batch_norm_1,
            refine_conv,
            up_conv_2,
            conv_out,
        }
    }
}

/// Keypoint 2D head: upsamples backbone features to 1/4 resolution and predicts
/// 25 channels (22 keypoint heatmaps + 1 center heatmap + 2 shared offsets).
#[derive(Module, Debug)]
pub struct Keypoint2DHead<B: Backend> {
    up_conv_1: ConvTranspose2d<B>,
    batch_norm_1: BatchNorm<B>,
    refine_conv: Conv2d<B>,
    up_conv_2: ConvTranspose2d<B>,
    conv_out: Conv2d<B>,
}

impl<B: Backend> Keypoint2DHead<B> {
    pub fn forward(&self, backbone_output: DINOv3Output<B>) -> Tensor<B, 4> {
        let mut patch_tokens = backbone_output.patch_tokens.permute([0, 3, 1, 2]);
        patch_tokens = self.up_conv_1.forward(patch_tokens);
        patch_tokens = gelu(self.batch_norm_1.forward(patch_tokens));
        patch_tokens = gelu(self.refine_conv.forward(patch_tokens));
        patch_tokens = self.up_conv_2.forward(patch_tokens);
        patch_tokens = gelu(patch_tokens);
        self.conv_out.forward(patch_tokens)
    }
}

/// Split model output [B, n_keypoints+3, H, W] into:
/// - keypoint heatmaps: [B, n_keypoints, H, W] (channels 0..n_kp)
/// - center heatmap: [B, 1, H, W] (channel n_kp)
/// - offsets: [B, 2, H, W] (channels n_kp+1..n_kp+3)
///   Shared offsets in keypoint→center direction.
///   Stored as (center - pixel) / dims; inference recovers center = keypoint + offset * dims.
pub fn split_model_output<B: Backend>(
    output: Tensor<B, 4>,
    n_keypoints: usize,
) -> (Tensor<B, 4>, Tensor<B, 4>, Tensor<B, 4>) {
    let keypoint_heatmaps = output.clone().slice(s![.., 0..n_keypoints, .., ..]);
    let center_heatmap = output.clone().slice(s![.., n_keypoints..n_keypoints + 1, .., ..]);
    let offsets = output.slice(s![.., n_keypoints + 1..n_keypoints + 3, .., ..]);
    (keypoint_heatmaps, center_heatmap, offsets)
}

/// Output of the keypoint head forward pass: predictions, loss, and all targets used for it.
pub struct Keypoint2DHeadOutput<B: Backend> {
    pub output: Tensor<B, 4>,
    pub loss: Tensor<B, 1>,
    pub targets: Tensor<B, 4>,
    pub center_targets: Tensor<B, 4>,
    pub offset_targets: Tensor<B, 4>,
    pub images: Option<Tensor<B, 4>>,
    pub pose_2d: Option<Tensor<B, 4>>,
}

impl<B: Backend> Adaptor<PCKInput<B>> for Keypoint2DHeadOutput<B> {
    fn adapt(&self) -> PCKInput<B> {
        PCKInput {
            tensor: self.output.clone(),
            targets: self.targets.clone(),
        }
    }
}

impl<B: Backend> Adaptor<LossInput<B>> for Keypoint2DHeadOutput<B> {
    fn adapt(&self) -> LossInput<B> {
        LossInput::new(self.loss.clone())
    }
}

impl<B: Backend> Adaptor<ImagePlotInput<B>> for Keypoint2DHeadOutput<B> {
    fn adapt(&self) -> ImagePlotInput<B> {
        ImagePlotInput {
            predictions: self.output.clone(),
            targets: self.targets.clone(),
            images: self.images.clone(),
            pose_2d: self.pose_2d.clone(),
            skeleton: HORSE10_SKELETON,
        }
    }
}

impl<B: Backend> ItemLazy for Keypoint2DHeadOutput<B> {
    type ItemSync = Keypoint2DHeadOutput<Flex>;

    fn sync(self) -> Self::ItemSync {
        let mut transaction = Transaction::default()
            .register(self.output)
            .register(self.loss)
            .register(self.targets)
            .register(self.center_targets)
            .register(self.offset_targets);

        if let Some(images) = &self.images {
            transaction = transaction.register(images.to_owned());
        }
        if let Some(pose_2d) = &self.pose_2d {
            transaction = transaction.register(pose_2d.to_owned());
        }

        let data: Vec<TensorData> = transaction
            .execute()
            .try_into()
            .expect("Correct amount of tensor data");

        let device = &Default::default();
        let mut data_iter = data.into_iter();

        Keypoint2DHeadOutput {
            output: Tensor::from_data(data_iter.next().unwrap(), device),
            loss: Tensor::from_data(data_iter.next().unwrap(), device),
            targets: Tensor::from_data(data_iter.next().unwrap(), device),
            center_targets: Tensor::from_data(data_iter.next().unwrap(), device),
            offset_targets: Tensor::from_data(data_iter.next().unwrap(), device),
            images: if self.images.is_some() {
                Some(Tensor::from_data(data_iter.next().unwrap(), device))
            } else {
                None
            },
            pose_2d: if self.pose_2d.is_some() {
                Some(Tensor::from_data(data_iter.next().unwrap(), device))
            } else {
                None
            },
        }
    }
}

// pub fn keypoint_loss<B: Backend>(x: Tensor<B, 4>, y: Tensor<B, 4>) -> Tensor<B, 1> {

// }

/// Generate Gaussian heatmaps for keypoints
///
/// # Arguments
/// * `joint_positions` - Vector of batch elements, where each Tensor is [n_subject, n_joints, 3]
///   with each innermost element being (x, y, visibility). n_subject may vary per batch but n_joints
///   must be the same across all batches. The 3rd dimension is the visibility flag.
/// * `heatmap_size` - (height, width) of the output heatmap
/// * `sigma` - Standard deviation of the Gaussian
/// * `device` - Device to create tensors on
///
/// # Returns
/// Tensor of shape [batch_size, n_joints, height, width] where joints from different persons
/// at the same joint index are summed together in the same channel. Only visible joints
/// (visibility > 0) contribute to the heatmap.
pub fn generate_gaussian_heatmap<B: Backend>(
    joint_positions: Vec<Tensor<B, 3>>,
    heatmap_size: (usize, usize),
    sigma: f32,
    device: &B::Device,
) -> Tensor<B, 4> {
    let (height, width) = heatmap_size;
    let batch_size = joint_positions.len();

    // Create coordinate grids once (outside the loop) - shared for all batch items
    let y_coords: Tensor<B, 1> = Tensor::arange(0..height as i64, device).float();
    let x_coords: Tensor<B, 1> = Tensor::arange(0..width as i64, device).float();

    let y_grid = y_coords
        .unsqueeze::<2>()
        .transpose()
        .expand([height, width]);
    let x_grid = x_coords.unsqueeze::<2>().expand([height, width]);

    // Reshape grids to [1, 1, height, width] for broadcasting
    let y_grid_4d = y_grid.unsqueeze::<4>().unsqueeze::<4>();
    let x_grid_4d = x_grid.unsqueeze::<4>().unsqueeze::<4>();

    // Process each batch element
    let mut heatmaps: Vec<Tensor<B, 4>> = Vec::with_capacity(batch_size);

    for batch_joints in joint_positions {
        // batch_joints is [n_subjects, n_joints, 3] where 3rd dim is visibility
        let shape = batch_joints.dims();
        let n_subjects = shape[0];
        let n_joints = shape[1];

        if n_subjects == 0 || n_joints == 0 {
            // Return zero heatmap for this batch
            heatmaps.push(Tensor::zeros([1, n_joints, height, width], device));
            continue;
        }

        // Extract all joint positions and visibility at once
        // batch_joints: [n_subject, n_joints, 3] where dim 2 is (x, y, visibility)
        // Note: We keep 2 clones (for jx and jy) but the main optimization is coordinate grids created once outside the loop
        let jx = batch_joints.clone().slice(s![.., .., 0..1]); // [n_subject, n_joints, 1]
        let jy = batch_joints.clone().slice(s![.., .., 1..2]); // [n_subject, n_joints, 1]
        let visibility = batch_joints.slice(s![.., .., 2..3]); // [n_subject, n_joints, 1]

        // Clamp joint positions to heatmap bounds to avoid Gaussians centered outside the heatmap
        let jx = jx.clamp(0.0, width as f32 - 1.0);
        let jy = jy.clamp(0.0, height as f32 - 1.0);

        // Create visibility mask: only visible joints (visibility > 0) will get Gaussians
        // Expanded to [n_subject, n_joints, 1, 1] for broadcasting later
        let visibility_4d = visibility.reshape([n_subjects, n_joints, 1, 1]);

        // Reshape to [n_subject, n_joints, 1, 1] for broadcasting
        let jx_4d = jx.reshape([n_subjects, n_joints, 1, 1]);
        let jy_4d = jy.reshape([n_subjects, n_joints, 1, 1]);

        // Expand all to [n_subject, n_joints, height, width]
        let y_expanded = y_grid_4d
            .clone()
            .expand([n_subjects, n_joints, height, width]);
        let x_expanded = x_grid_4d
            .clone()
            .expand([n_subjects, n_joints, height, width]);
        let jx_expanded = jx_4d.expand([n_subjects, n_joints, height, width]);
        let jy_expanded = jy_4d.expand([n_subjects, n_joints, height, width]);
        let visibility_expanded = visibility_4d.expand([n_subjects, n_joints, height, width]);

        // Compute squared distances for ALL joints simultaneously
        let dx = x_expanded - jx_expanded;
        let dy = y_expanded - jy_expanded;
        let dist_sq = dx.powf_scalar(2.0) + dy.powf_scalar(2.0);

        // Apply Gaussian: exp(-dist_sq / (2 * sigma^2))
        let sigma_sq = sigma * sigma;
        let gaussian = (-dist_sq / (2.0 * sigma_sq)).exp();

        // Apply visibility mask: multiply by visibility (1.0 for visible, 0.0 for invisible)
        let gaussian_masked = gaussian * visibility_expanded;

        // Sum across persons: [n_subject, n_joints, height, width] -> [n_joints, height, width]
        // Clamp to [0, 1] so overlapping Gaussians from multiple subjects don't produce
        // target values > 1.0, which would push the model (using raw logits, no sigmoid)
        // to predict unnaturally high activations.
        let summed_heatmap = gaussian_masked.sum_dim(0).clamp(0.0, 1.0);

        // Add batch dimension: [1, n_joints, height, width]
        let batch_heatmap = summed_heatmap.unsqueeze::<4>();
        heatmaps.push(batch_heatmap);
    }

    // Stack all batch heatmaps: [batch_size, n_joints, height, width]
    Tensor::cat(heatmaps, 0)
}

/// Generate center heatmaps for multi-subject pose estimation (DEKR-style).
///
/// For each subject, the "center" is the centroid of all visible keypoints.
/// A Gaussian is placed at each subject's center. When multiple subjects are present,
/// their center Gaussians are summed and clamped to [0, 1].
///
/// # Arguments
/// * `joint_positions` - Vec of tensors, each [n_subjects, n_joints, 3] (x, y, visibility)
/// * `heatmap_size` - (height, width) of the output
/// * `sigma` - Standard deviation for the center Gaussian
/// * `device` - Device
///
/// # Returns
/// Tensor of shape [batch_size, 1, height, width] with center Gaussians.
pub fn generate_center_heatmap<B: Backend>(
    joint_positions: Vec<Tensor<B, 3>>,
    heatmap_size: (usize, usize),
    sigma: f32,
    device: &B::Device,
) -> Tensor<B, 4> {
    let (height, width) = heatmap_size;
    let batch_size = joint_positions.len();

    let y_coords: Tensor<B, 1> = Tensor::arange(0..height as i64, device).float();
    let x_coords: Tensor<B, 1> = Tensor::arange(0..width as i64, device).float();

    let y_grid = y_coords
        .unsqueeze::<2>()
        .transpose()
        .expand([height, width]);
    let x_grid = x_coords.unsqueeze::<2>().expand([height, width]);

    let y_grid_2d = y_grid.unsqueeze::<4>().unsqueeze::<4>();
    let x_grid_2d = x_grid.unsqueeze::<4>().unsqueeze::<4>();

    let sigma_sq = sigma * sigma;
    let mut heatmaps: Vec<Tensor<B, 4>> = Vec::with_capacity(batch_size);

    for batch_joints in joint_positions {
        let shape = batch_joints.dims();
        let n_subjects = shape[0];
        let n_joints = shape[1];

        if n_subjects == 0 || n_joints == 0 {
            heatmaps.push(Tensor::zeros([1, 1, height, width], device));
            continue;
        }

        let jx = batch_joints.clone().slice(s![.., .., 0..1]);
        let jy = batch_joints.clone().slice(s![.., .., 1..2]);
        let visibility = batch_joints.clone().slice(s![.., .., 2..3]);

        let jx = jx.clamp(0.0, width as f32 - 1.0);
        let jy = jy.clamp(0.0, height as f32 - 1.0);

        let jx_data = jx.into_data().to_vec::<f32>().unwrap();
        let jy_data = jy.into_data().to_vec::<f32>().unwrap();
        let vis_data = visibility.into_data().to_vec::<f32>().unwrap();

        // Compute per-subject center as the mean of visible keypoints
        let mut center_gaussians: Vec<Tensor<B, 2>> = Vec::with_capacity(n_subjects);

        for s in 0..n_subjects {
            let mut sum_x = 0.0f32;
            let mut sum_y = 0.0f32;
            let mut count = 0.0f32;
            for j in 0..n_joints {
                if vis_data[s * n_joints + j] > 0.0 {
                    sum_x += jx_data[s * n_joints + j];
                    sum_y += jy_data[s * n_joints + j];
                    count += 1.0;
                }
            }

            if count == 0.0 {
                center_gaussians.push(Tensor::zeros([height, width], device));
                continue;
            }

            let cx = sum_x / count;
            let cy = sum_y / count;

            let cx_2d = Tensor::<B, 1>::from_data([cx].as_slice(), device)
                .reshape([1, 1])
                .expand([height, width]);
            let cy_2d = Tensor::<B, 1>::from_data([cy].as_slice(), device)
                .reshape([1, 1])
                .expand([height, width]);

            let dx = x_grid_2d.clone().squeeze_dim::<3>(0).squeeze_dim::<2>(0) - cx_2d;
            let dy = y_grid_2d.clone().squeeze_dim::<3>(0).squeeze_dim::<2>(0) - cy_2d;
            let dist_sq = dx.powf_scalar(2.0) + dy.powf_scalar(2.0);
            let gauss = (-dist_sq / (2.0 * sigma_sq)).exp();
            center_gaussians.push(gauss);
        }

        // Sum across subjects and clamp to [0, 1]
        let stacked = Tensor::stack::<3>(center_gaussians, 0); // [n_subjects, H, W]
        let summed = stacked.sum_dim(0).clamp(0.0, 1.0); // [H, W]
        heatmaps.push(summed.unsqueeze::<4>()); // [1, 1, H, W]
    }

    Tensor::cat(heatmaps, 0)
}
/// Generate shared 2-channel offset maps in keypoint->center direction.
///
/// For each subject, the "center" is the centroid of all visible keypoints.
/// The offset target at each pixel is (center - pixel) / dims -- pointing from
/// each pixel toward the subject's center. This is the same for all keypoint types,
/// so only 2 channels (dx, dy) are needed instead of per-keypoint-type channels.
///
/// The offset loss weight at each pixel is the sum of per-keypoint adaptive-sigma
/// Gaussians: each visible keypoint contributes a Gaussian centered on itself,
/// with sigma scaled by the keypoint's distance to the center (far keypoints get
/// wider supervision). This spreads the supervision region across the entire
/// subject body, preventing positional memorization.
///
/// When multiple subjects overlap, the subject with the highest weight at each
/// pixel wins.
///
/// # Arguments
/// * `joint_positions` - Vec of tensors, each [n_subjects, n_joints, 3] (x, y, visibility)
/// * `heatmap_size` - (height, width) of the output
/// * `sigma` - Base standard deviation for Gaussians (adapted per keypoint)
/// * `device` - Device
///
/// # Returns
/// * offset_maps: [batch_size, 2, height, width] - normalized (dx, dy) in keypoint->center
///   direction. Channel 0 = dx, channel 1 = dy.
/// * offset_weights: [batch_size, 1, height, width] - summed per-keypoint adaptive-sigma
///   Gaussian weights for offset loss weighting (zero where no keypoint is visible).
pub fn generate_offset_maps<B: Backend>(
    joint_positions: Vec<Tensor<B, 3>>,
    heatmap_size: (usize, usize),
    sigma: f32,
    device: &B::Device,
) -> (Tensor<B, 4>, Tensor<B, 4>) {
    let (height, width) = heatmap_size;
    let batch_size = joint_positions.len();

    let y_coords: Tensor<B, 1> = Tensor::arange(0..height as i64, device).float();
    let x_coords: Tensor<B, 1> = Tensor::arange(0..width as i64, device).float();

    let y_grid = y_coords
        .unsqueeze::<2>()
        .transpose()
        .expand([height, width]);
    let x_grid = x_coords.unsqueeze::<2>().expand([height, width]);

    let y_grid_4d = y_grid.unsqueeze::<4>().unsqueeze::<4>();
    let x_grid_4d = x_grid.unsqueeze::<4>().unsqueeze::<4>();

    let x_grid_2d = x_grid_4d.clone().squeeze_dim::<3>(0).squeeze_dim::<2>(0);
    let y_grid_2d = y_grid_4d.clone().squeeze_dim::<3>(0).squeeze_dim::<2>(0);

    let width_f = width as f32;
    let height_f = height as f32;
    let heatmap_diag = (width_f * width_f + height_f * height_f).sqrt();

    let mut offset_maps: Vec<Tensor<B, 4>> = Vec::with_capacity(batch_size);
    let mut offset_weights_batch: Vec<Tensor<B, 4>> = Vec::with_capacity(batch_size);

    for batch_joints in joint_positions {
        let shape = batch_joints.dims();
        let n_subjects = shape[0];
        let n_joints = shape[1];

        if n_subjects == 0 || n_joints == 0 {
            offset_maps.push(Tensor::zeros([1, 2, height, width], device));
            offset_weights_batch.push(Tensor::zeros([1, 1, height, width], device));
            continue;
        }

        let jx = batch_joints.clone().slice(s![.., .., 0..1]);
        let jy = batch_joints.clone().slice(s![.., .., 1..2]);
        let visibility = batch_joints.clone().slice(s![.., .., 2..3]);

        let jx = jx.clamp(0.0, width as f32 - 1.0);
        let jy = jy.clamp(0.0, height as f32 - 1.0);

        let jx_data = jx.clone().into_data().to_vec::<f32>().unwrap();
        let jy_data = jy.clone().into_data().to_vec::<f32>().unwrap();
        let vis_data = visibility.clone().into_data().to_vec::<f32>().unwrap();

        // Compute per-subject center as the mean of visible keypoints
        let mut centers_x = Vec::with_capacity(n_subjects);
        let mut centers_y = Vec::with_capacity(n_subjects);
        let mut has_visible = Vec::with_capacity(n_subjects);

        for s in 0..n_subjects {
            let mut sum_x = 0.0f32;
            let mut sum_y = 0.0f32;
            let mut count = 0.0f32;
            for j in 0..n_joints {
                if vis_data[s * n_joints + j] > 0.0 {
                    sum_x += jx_data[s * n_joints + j];
                    sum_y += jy_data[s * n_joints + j];
                    count += 1.0;
                }
            }
            if count > 0.0 {
                centers_x.push(sum_x / count);
                centers_y.push(sum_y / count);
                has_visible.push(true);
            } else {
                centers_x.push(0.0);
                centers_y.push(0.0);
                has_visible.push(false);
            }
        }

        // For each subject, compute the shared offset target (keypoint->center) and
        // per-keypoint adaptive-sigma Gaussian weights.
        // Offset target: (center - pixel) / dims -- same for all keypoints of this subject.
        // Per-keypoint weight: Gaussian with adaptive sigma based on deviation (keypoint-to-center distance).
        let mut subject_offsets: Vec<Tensor<B, 3>> = Vec::with_capacity(n_subjects); // [2, H, W] per subject
        let mut subject_weights: Vec<Tensor<B, 2>> = Vec::with_capacity(n_subjects); // [H, W] per subject

        for s in 0..n_subjects {
            if !has_visible[s] {
                subject_offsets.push(Tensor::zeros([2, height, width], device));
                subject_weights.push(Tensor::zeros([height, width], device));
                continue;
            }

            let cx_s = centers_x[s];
            let cy_s = centers_y[s];

            // Offset target: (center - pixel) / dims -- same for all keypoints of this subject
            let cx_2d = Tensor::<B, 1>::from_data([cx_s].as_slice(), device)
                .reshape([1, 1])
                .expand([height, width]);
            let cy_2d = Tensor::<B, 1>::from_data([cy_s].as_slice(), device)
                .reshape([1, 1])
                .expand([height, width]);

            let off_x = (cx_2d - x_grid_2d.clone()) / width_f;
            let off_y = (cy_2d - y_grid_2d.clone()) / height_f;
            let off = Tensor::cat(vec![off_x.unsqueeze::<3>(), off_y.unsqueeze::<3>()], 0); // [2, H, W]
            subject_offsets.push(off);

            // Per-keypoint adaptive-sigma Gaussian weights, summed into [H, W]
            let mut kp_weights: Vec<Tensor<B, 2>> = Vec::with_capacity(n_joints);
            for j in 0..n_joints {
                let vis = vis_data[s * n_joints + j];
                if vis <= 0.0 {
                    kp_weights.push(Tensor::zeros([height, width], device));
                    continue;
                }

                let kx = jx_data[s * n_joints + j];
                let ky = jy_data[s * n_joints + j];

                // Deviation: distance from keypoint to center
                let dev = ((kx - cx_s).powi(2) + (ky - cy_s).powi(2)).sqrt();

                // Adaptive sigma: base sigma scaled by normalized deviation.
                // Far keypoints get wider supervision (more training signal for long offsets).
                let adaptive_sigma = sigma * (1.0 + dev / heatmap_diag);
                let adaptive_sigma_sq = adaptive_sigma * adaptive_sigma;

                // Gaussian weight for this keypoint at every pixel
                let kx_2d = Tensor::<B, 1>::from_data([kx].as_slice(), device)
                    .reshape([1, 1])
                    .expand([height, width]);
                let ky_2d = Tensor::<B, 1>::from_data([ky].as_slice(), device)
                    .reshape([1, 1])
                    .expand([height, width]);

                let dx_kp = x_grid_2d.clone() - kx_2d;
                let dy_kp = y_grid_2d.clone() - ky_2d;
                let dist_sq = dx_kp.powf_scalar(2.0) + dy_kp.powf_scalar(2.0);
                let gauss = (-dist_sq / (2.0 * adaptive_sigma_sq)).exp();
                kp_weights.push(gauss);
            }
            // Sum across keypoints: [n_joints, H, W] -> [H, W]
            let stacked = Tensor::stack::<3>(kp_weights, 0); // [n_joints, H, W]
            let weight = stacked.sum_dim(0).squeeze_dim::<2>(0); // [H, W]
            subject_weights.push(weight);
        }

        // At each pixel, pick the offset and weight from the subject with the highest weight.
        let stacked_offsets = Tensor::stack::<4>(subject_offsets, 0); // [n_subjects, 2, H, W]
        let stacked_weights = Tensor::stack::<3>(subject_weights, 0); // [n_subjects, H, W]

        let offset_data = stacked_offsets.to_data().to_vec::<f32>().unwrap();
        let weight_data = stacked_weights.to_data().to_vec::<f32>().unwrap();

        let mut final_offset = vec![0.0f32; 2 * height * width];
        let mut final_weight = vec![0.0f32; height * width];

        for y in 0..height {
            for x in 0..width {
                let pix_idx = y * width + x;

                let mut best_s = 0;
                let mut best_w = 0.0f32;
                for s in 0..n_subjects {
                    let w = weight_data[s * height * width + pix_idx];
                    if w > best_w {
                        best_w = w;
                        best_s = s;
                    }
                }

                if best_w > 0.0 {
                    let dx = offset_data[best_s * 2 * height * width + 0 * height * width + pix_idx];
                    let dy = offset_data[best_s * 2 * height * width + 1 * height * width + pix_idx];
                    final_offset[0 * height * width + pix_idx] = dx;
                    final_offset[1 * height * width + pix_idx] = dy;
                    final_weight[pix_idx] = best_w;
                }
            }
        }

        let offset_tensor = Tensor::<B, 1>::from_data(final_offset.as_slice(), device)
            .reshape([1, 2, height, width]);
        let weight_tensor = Tensor::<B, 1>::from_data(final_weight.as_slice(), device)
            .reshape([1, 1, height, width]);

        offset_maps.push(offset_tensor);
        offset_weights_batch.push(weight_tensor);
    }

    (
        Tensor::cat(offset_maps, 0),
        Tensor::cat(offset_weights_batch, 0),
    )
}


/// Extract keypoints from heatmaps supporting multiple subjects.
///
/// Uses threshold-based approach:
/// 1. Apply threshold to find all candidate pixels
/// 2. Filter to local maxima
/// 3. Optionally refine using cosine similarity on backbone feature patches
///
/// # Arguments
/// * `heatmaps` - Tensor of shape [batch, n_joints, height, width]
/// * `_patch_tokens` - Optional backbone patch tokens of shape [batch, h_patches, w_patches, d_model] for cosine similarity refinement
/// * `_patch_size` - Patch size for mapping heatmap coordinates to patch coordinates
/// * `threshold` - Confidence threshold (default 0.75)
/// * `device` - Device for tensor operations
///
/// # Returns
/// Vector of tensors, one per batch element, each of shape [n_detections, 4]
/// where each row is (joint_id, x, y, confidence) and confidence > threshold.
/// For multi-subject, this can return multiple detections per joint.
/// - n_detections: Total number of detections across all joints for this batch element
/// - joint_id: Which joint this detection belongs to (0..n_joints-1)
/// - x, y: Keypoint coordinates in heatmap space
/// - confidence: Heatmap value at (x, y)
pub fn extract_keypoints_multi_subject<B: Backend>(
    heatmaps: &Tensor<B, 4>,
    _patch_tokens: Option<&Tensor<B, 4>>,
    _patch_size: Option<usize>,
    mut threshold: Option<f32>,
    device: &B::Device,
) -> Vec<Tensor<B, 2>> {
    let threshold_val = threshold.get_or_insert(0.75).to_owned();
    let batch_size = heatmaps.shape()[0];
    let n_joints = heatmaps.shape()[1];
    let height = heatmaps.shape()[2];
    let width = heatmaps.shape()[3];

    let mut results = Vec::with_capacity(batch_size);

    // Pad all heatmaps at once for neighbor comparison: [batch, n_joints, height+2, width+2]
    let padded_all = heatmaps
        .clone()
        .pad([(0, 0), (0, 0), (1, 1), (1, 1)], PadMode::Constant(0.0));

    // Extract center values: [batch, n_joints, height, width]
    let center = padded_all
        .clone()
        .slice(s![.., .., 1..height + 1, 1..width + 1]);

    // Get all 8 neighbors using slicing
    let neighbors = [
        padded_all.clone().slice(s![.., .., 0..height, 0..width]), // top-left
        padded_all
            .clone()
            .slice(s![.., .., 0..height, 1..width + 1]), // top
        padded_all
            .clone()
            .slice(s![.., .., 0..height, 2..width + 2]), // top-right
        padded_all
            .clone()
            .slice(s![.., .., 1..height + 1, 0..width]), // left
        padded_all
            .clone()
            .slice(s![.., .., 1..height + 1, 2..width + 2]), // right
        padded_all
            .clone()
            .slice(s![.., .., 2..height + 2, 0..width]), // bottom-left
        padded_all
            .clone()
            .slice(s![.., .., 2..height + 2, 1..width + 1]), // bottom
        padded_all.slice(s![.., .., 2..height + 2, 2..width + 2]), // bottom-right
    ];

    // Check if center is greater than all neighbors (vectorized)
    let mut is_max = center.clone().greater(neighbors[0].clone());
    for neighbor in &neighbors[1..] {
        is_max = is_max.bool_and(center.clone().greater(neighbor.clone()));
    }

    // Apply threshold mask (vectorized)
    let above_threshold = center.clone().greater_elem(threshold_val);

    let is_local_max = is_max.bool_and(above_threshold);

    // For multi-subject, we need to find ALL local maxima above threshold, not just argmax
    // Each detection includes: (joint_id, x, y, confidence)
    // This allows callers to know which joint each detection belongs to

    for batch_idx in 0..batch_size {
        let mut batch_detections = Vec::new();

        for joint_idx in 0..n_joints {
            // Extract the heatmap for this (batch, joint)
            let joint_heatmap = center.clone().slice(s![batch_idx, joint_idx, .., ..]);
            let joint_local_max_mask = is_local_max.clone().slice(s![batch_idx, joint_idx, .., ..]);

            // Convert to CPU data for iteration
            let local_max_data = joint_local_max_mask.clone().into_data().convert::<bool>();
            let heatmap_data = joint_heatmap.clone().into_data().convert::<f32>();

            // Find all positions where we have local maxima above threshold
            let height_usize = height as usize;
            let width_usize = width as usize;

            for y in 0..height_usize {
                for x in 0..width_usize {
                    let flat_idx = y * width_usize + x;
                    let is_candidate = local_max_data.bytes[flat_idx] != 0;

                    if is_candidate {
                        // Get the confidence value
                        let confidence: f32 = f32::from_le_bytes(
                            heatmap_data.bytes[flat_idx * 4..(flat_idx + 1) * 4]
                                .try_into()
                                .unwrap(),
                        );

                        // Only add if confidence is above threshold
                        if confidence > threshold_val {
                            // Include joint_id in the detection: (joint_id, x, y, confidence)
                            batch_detections.push((
                                joint_idx as f32,
                                x as f32,
                                y as f32,
                                confidence,
                            ));
                        }
                    }
                }
            }
        }

        // Convert batch_detections to tensor of shape [n_detections, 4]
        // Each row is (joint_id, x, y, confidence)
        if !batch_detections.is_empty() {
            let mut coords_data = Vec::with_capacity(batch_detections.len() * 4);
            for (joint_id, x, y, conf) in batch_detections.drain(..) {
                coords_data.push(joint_id);
                coords_data.push(x);
                coords_data.push(y);
                coords_data.push(conf);
            }

            let detection_tensor = Tensor::<B, 1>::from_data(coords_data.as_slice(), device)
                .reshape([coords_data.len() / 4, 4]);
            results.push(detection_tensor);
        } else {
            // Return empty tensor if no detections
            let empty_tensor = Tensor::zeros([0, 4], device);
            results.push(empty_tensor);
        }
    }

    results
}

/// A detected keypoint: (joint_id, x, y, confidence)
pub struct KeypointDetection {
    pub joint_id: usize,
    pub x: f32,
    pub y: f32,
    pub confidence: f32,
}

/// A grouped pose instance: keypoints indexed by joint_id, with [x, y, confidence].
/// Missing keypoints have confidence 0.
pub struct GroupedPose {
    pub keypoints: Vec<[f32; 3]>, // [n_joints, 3]
}

/// Multi-subject inference using center heatmap detection + keypoint->center offset grouping.
///
/// Hybrid approach combining the center heatmap (for reliable subject detection)
/// with keypoint->center offsets (for keypoint-to-subject assignment):
///
/// 1. Detect center peaks from the center heatmap (NMS + threshold) -> each peak is a subject
/// 2. Detect keypoint peaks from keypoint heatmaps (NMS + threshold) -> each peak is a keypoint
/// 3. For each detected keypoint, read the shared 2-channel offset at that keypoint's position
///    to predict its subject's center: predicted_center = keypoint + offset * dims
/// 4. Assign each keypoint to the nearest detected center peak (within cluster radius)
/// 5. Each center peak becomes a GroupedPose with all assigned keypoints
///
/// This approach generalizes better than pure center->keypoint regression because:
/// - The offset regression is simpler (one stable target: the centroid) vs 22 distinct targets
/// - Keypoint detection + offset read happens at keypoint locations (where features are strong),
///   not at center locations (which may not have distinctive visual features)
/// - The center heatmap provides reliable subject detection without clustering heuristics
///
/// # Arguments
/// * `model_output` - Raw model output [B, n_keypoints+3, H, W]
/// * `n_keypoints` - Number of keypoint channels
/// * `keypoint_threshold` - Minimum keypoint heatmap value for a keypoint to be detected
/// * `center_threshold` - Minimum center heatmap value for a subject to be detected
/// * `device` - Device
///
/// # Returns
/// Vec (per batch element) of GroupedPose instances.
pub fn multi_subject_inference<B: Backend>(
    model_output: &Tensor<B, 4>,
    n_keypoints: usize,
    keypoint_threshold: f32,
    center_threshold: f32,
    device: &B::Device,
) -> Vec<Vec<GroupedPose>> {
    let (keypoint_heatmaps, center_heatmap, offsets) =
        split_model_output(model_output.clone(), n_keypoints);

    let batch_size = keypoint_heatmaps.shape()[0];
    let height = offsets.shape()[2];
    let width = offsets.shape()[3];
    let heatmap_dim = height.max(width) as f32;

    // Step 1: Detect center peaks from center heatmap (NMS + threshold)
    let center_detections = extract_keypoints_multi_subject(
        &center_heatmap,
        None::<&Tensor<B, 4>>,
        None,
        Some(center_threshold),
        device,
    );

    // Step 2: Detect keypoint peaks from keypoint heatmaps (NMS + threshold)
    let keypoint_detections = extract_keypoints_multi_subject(
        &keypoint_heatmaps,
        None::<&Tensor<B, 4>>,
        None,
        Some(keypoint_threshold),
        device,
    );

    let mut all_poses = Vec::with_capacity(batch_size);

    for batch_idx in 0..batch_size {
        // Parse center detections — each center peak is one subject
        let center_data = center_detections[batch_idx].to_data().to_vec::<f32>().unwrap();
        let centers: Vec<(f32, f32)> = center_data
            .chunks(4)
            .filter(|c| c.len() == 4)
            .map(|c| (c[1], c[2])) // (x, y)
            .collect();

        if centers.is_empty() {
            all_poses.push(Vec::new());
            continue;
        }

        // Parse keypoint detections
        let kp_data = keypoint_detections[batch_idx].to_data().to_vec::<f32>().unwrap();
        let mut detections: Vec<KeypointDetection> = Vec::new();
        for chunk in kp_data.chunks(4) {
            detections.push(KeypointDetection {
                joint_id: chunk[0] as usize,
                x: chunk[1],
                y: chunk[2],
                confidence: chunk[3],
            });
        }

        if detections.is_empty() {
            // Centers detected but no keypoints above threshold — return empty poses
            all_poses.push(Vec::new());
            continue;
        }

        // Read shared 2-channel offset data for this batch element
        // offsets: [B, 2, H, W] -> slice [1, 2, H, W] -> flatten to [2*H*W]
        let offset_data = offsets
            .clone()
            .slice(s![batch_idx..batch_idx + 1, .., .., ..])
            .into_data()
            .to_vec::<f32>()
            .unwrap();

        let hw = height * width;

        // Step 3: For each keypoint detection, compute predicted center using offsets.
        // Offset at (px, py) is normalized to [-1, 1] by heatmap dimensions.
        // Denormalize: dx_px = dx * width, dy_px = dy * height.
        // predicted_center = (keypoint_pos + offset_px)
        let predicted_centers: Vec<(f32, f32)> = detections
            .iter()
            .map(|det| {
                let px = det.x.round().clamp(0.0, (width - 1) as f32) as usize;
                let py = det.y.round().clamp(0.0, (height - 1) as f32) as usize;
                let flat_idx = py * width + px;

                let dx = offset_data[0 * hw + flat_idx] * width as f32;
                let dy = offset_data[1 * hw + flat_idx] * height as f32;

                (det.x + dx, det.y + dy)
            })
            .collect();

        // Step 4: Assign each keypoint to the nearest detected center peak.
        // Use adaptive cluster radius based on center spacing.
        let cluster_radius = if centers.len() < 2 {
            heatmap_dim * 0.08
        } else {
            // Median pairwise distance between centers, clamped to [2, heatmap_dim * 0.15]
            let mut distances: Vec<f32> = Vec::new();
            for i in 0..centers.len() {
                for j in (i + 1)..centers.len() {
                    let dx = centers[i].0 - centers[j].0;
                    let dy = centers[i].1 - centers[j].1;
                    distances.push((dx * dx + dy * dy).sqrt());
                }
            }
            distances.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mid = distances.len() / 2;
            let median = if distances.len() % 2 == 0 {
                (distances[mid - 1] + distances[mid]) / 2.0
            } else {
                distances[mid]
            };
            median.clamp(2.0, heatmap_dim * 0.15)
        };
        let cluster_radius_sq = cluster_radius * cluster_radius;

        // Initialize poses for each detected center
        let mut poses: Vec<GroupedPose> = centers
            .iter()
            .map(|_| GroupedPose {
                keypoints: vec![[0.0f32; 3]; n_keypoints],
            })
            .collect();

        // Assign each keypoint detection to the nearest center peak
        for (det_idx, det) in detections.iter().enumerate() {
            let (pcx, pcy) = predicted_centers[det_idx];

            // Find nearest center peak
            let mut best_center: Option<usize> = None;
            let mut best_dist = f32::MAX;
            for (ci, &(cx, cy)) in centers.iter().enumerate() {
                let dist = (cx - pcx).powi(2) + (cy - pcy).powi(2);
                if dist < best_dist {
                    best_dist = dist;
                    best_center = Some(ci);
                }
            }

            // Assign keypoint to the nearest center if within cluster radius
            if best_center.is_some() && best_dist < cluster_radius_sq {
                let ci = best_center.unwrap();
                let j = det.joint_id.min(n_keypoints - 1);
                // Keep highest confidence detection per joint
                if poses[ci].keypoints[j][2] < det.confidence {
                    poses[ci].keypoints[j] = [det.x, det.y, det.confidence];
                }
            }
        }

        // Sort by number of visible keypoints (most first) for consistent ordering
        poses.sort_by(|a, b| {
            let ca = a.keypoints.iter().filter(|kp| kp[2] > 0.0).count();
            let cb = b.keypoints.iter().filter(|kp| kp[2] > 0.0).count();
            cb.cmp(&ca)
        });

        // Filter out poses with no visible keypoints
        poses.retain(|p| p.keypoints.iter().any(|kp| kp[2] > 0.0));

        all_poses.push(poses);
    }

    all_poses
}


#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::LibTorch;

    type Backend = LibTorch;

    #[test]
    fn test_gaussian_heatmap_single_batch_single_person() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;

        // Single batch, single person with 2 joints
        // joint_positions is Vec<Tensor<B, 3>> where each tensor is [n_subject, n_joints, 3]
        // with 3rd dimension being visibility (1.0 = visible)
        let joints_data: Vec<f32> = vec![
            5.0, 5.0, 1.0, // joint 0 (x, y, visibility)
            10.0, 10.0, 1.0, // joint 1 (x, y, visibility)
        ];
        let joint_tensor =
            Tensor::<Backend, 1>::from_data(joints_data.as_slice(), &device).reshape([1, 2, 3]);
        let joint_positions = vec![joint_tensor];

        let heatmap_size = (20, 20);
        let sigma = 2.0;

        let result =
            generate_gaussian_heatmap::<Backend>(joint_positions, heatmap_size, sigma, &device);

        // Shape should be [1, 2, 20, 20] (batch_size=1, n_joints=2, height=20, width=20)
        assert_eq!(result.dims(), [1, 2, 20, 20]);

        // Check that the peaks are at the correct positions
        let result_data = result.clone().into_data().convert::<f32>();
        let result_bytes = result_data.bytes;
        let result_shape = result_data.shape;

        // Calculate flat index for [0, 0, 5, 5]
        let idx_0 = 0 * result_shape[1] * result_shape[2] * result_shape[3]
            + 0 * result_shape[2] * result_shape[3]
            + 5 * result_shape[3]
            + 5;
        // Both should be close to 1.0 (the peak of a Gaussian at distance 0)
        let val_0: f32 =
            f32::from_le_bytes(result_bytes[idx_0 * 4..(idx_0 + 1) * 4].try_into().unwrap());
        assert!(
            val_0 > 0.99,
            "Joint 0 peak should be near 1.0, got {}",
            val_0
        );

        // Calculate flat index for [0, 1, 10, 10]
        let idx_1 = 0 * result_shape[1] * result_shape[2] * result_shape[3]
            + 1 * result_shape[2] * result_shape[3]
            + 10 * result_shape[3]
            + 10;
        let val_1: f32 =
            f32::from_le_bytes(result_bytes[idx_1 * 4..(idx_1 + 1) * 4].try_into().unwrap());
        assert!(
            val_1 > 0.99,
            "Joint 1 peak should be near 1.0, got {}",
            val_1
        );
    }

    #[test]
    fn test_gaussian_heatmap_multiple_batches() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;

        // Two batches, each with one person with one joint
        // joint_positions is Vec<Tensor<B, 3>> where each tensor is [n_subject, n_joints, 3]
        let joints_data_0: Vec<f32> = vec![5.0, 5.0, 1.0];
        let joint_tensor_0 =
            Tensor::<Backend, 1>::from_data(joints_data_0.as_slice(), &device).reshape([1, 1, 3]);

        let joints_data_1: Vec<f32> = vec![3.0, 3.0, 1.0];
        let joint_tensor_1 =
            Tensor::<Backend, 1>::from_data(joints_data_1.as_slice(), &device).reshape([1, 1, 3]);

        let joint_positions = vec![joint_tensor_0, joint_tensor_1];

        let heatmap_size = (10, 10);
        let sigma = 1.5;

        let result =
            generate_gaussian_heatmap::<Backend>(joint_positions, heatmap_size, sigma, &device);

        // Shape should be [2, 1, 10, 10]
        assert_eq!(result.dims(), [2, 1, 10, 10]);

        let result_data = result.clone().into_data().convert::<f32>();
        let result_bytes = result_data.bytes;
        let result_shape = result_data.shape;

        // Batch 0: peak at (5, 5)
        let idx_0 = 0 * result_shape[1] * result_shape[2] * result_shape[3]
            + 0 * result_shape[2] * result_shape[3]
            + 5 * result_shape[3]
            + 5;
        let val_0: f32 =
            f32::from_le_bytes(result_bytes[idx_0 * 4..(idx_0 + 1) * 4].try_into().unwrap());
        assert!(
            val_0 > 0.99,
            "Batch 0 peak at (5,5) should be near 1.0, got {}",
            val_0
        );

        // Batch 1: peak at (3, 3)
        let idx_1 = 1 * result_shape[1] * result_shape[2] * result_shape[3]
            + 0 * result_shape[2] * result_shape[3]
            + 3 * result_shape[3]
            + 3;
        let val_1: f32 =
            f32::from_le_bytes(result_bytes[idx_1 * 4..(idx_1 + 1) * 4].try_into().unwrap());
        assert!(
            val_1 > 0.99,
            "Batch 1 peak at (3,3) should be near 1.0, got {}",
            val_1
        );
    }

    #[test]
    fn test_gaussian_heatmap_multiple_persons() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;

        // Single batch with two persons, each with one joint
        // Both persons have 1 joint at index 0, so they should be summed in the same channel
        // joint_positions is Vec<Tensor<B, 3>> where each tensor is [n_subject, n_joints, 3]
        let joints_data: Vec<f32> = vec![
            2.0, 2.0, 1.0, // person 0, joint 0 (x, y, visibility)
            8.0, 8.0, 1.0, // person 1, joint 0 (x, y, visibility)
        ];
        let joint_tensor =
            Tensor::<Backend, 1>::from_data(joints_data.as_slice(), &device).reshape([2, 1, 3]);
        let joint_positions = vec![joint_tensor];

        let heatmap_size = (10, 10);
        let sigma = 1.0;

        let result =
            generate_gaussian_heatmap::<Backend>(joint_positions, heatmap_size, sigma, &device);

        // Shape should be [1, 1, 10, 10] (1 joint channel with both persons' positions summed)
        assert_eq!(result.dims(), [1, 1, 10, 10]);

        let result_data = result.clone().into_data().convert::<f32>();
        let result_bytes = result_data.bytes;
        let result_shape = result_data.shape;

        // Person 0 joint at (2, 2) and Person 1 joint at (8, 8)
        // Both contribute to channel 0, so we should see peaks at both locations
        // Person 0 joint at (2, 2)
        let idx_0 = 0 * result_shape[1] * result_shape[2] * result_shape[3]
            + 0 * result_shape[2] * result_shape[3]
            + 2 * result_shape[3]
            + 2;
        let val_0: f32 =
            f32::from_le_bytes(result_bytes[idx_0 * 4..(idx_0 + 1) * 4].try_into().unwrap());
        assert!(
            val_0 > 0.99,
            "Person 0 joint peak should be near 1.0, got {}",
            val_0
        );

        // Person 1 joint at (8, 8)
        let idx_1 = 0 * result_shape[1] * result_shape[2] * result_shape[3]
            + 0 * result_shape[2] * result_shape[3]
            + 8 * result_shape[3]
            + 8;
        let val_1: f32 =
            f32::from_le_bytes(result_bytes[idx_1 * 4..(idx_1 + 1) * 4].try_into().unwrap());
        assert!(
            val_1 > 0.99,
            "Person 1 joint peak should be near 1.0, got {}",
            val_1
        );
    }

    /// Test that overlapping Gaussians from multiple subjects are clamped to 1.0.
    /// Without clamping, two subjects with the same keypoint type at the same position
    /// would produce a heatmap value of 2.0, pushing the model to predict >1.0.
    #[test]
    fn test_gaussian_heatmap_overlap_clamped_to_one() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;

        // Two persons with the same joint at the SAME position (5, 5)
        let joints_data: Vec<f32> = vec![
            5.0, 5.0, 1.0, // person 0, joint 0
            5.0, 5.0, 1.0, // person 1, joint 0 (same position!)
        ];
        let joint_tensor =
            Tensor::<Backend, 1>::from_data(joints_data.as_slice(), &device).reshape([2, 1, 3]);
        let joint_positions = vec![joint_tensor];

        let heatmap_size = (10, 10);
        let sigma = 1.0;

        let result =
            generate_gaussian_heatmap::<Backend>(joint_positions, heatmap_size, sigma, &device);

        let result_data = result.clone().into_data().convert::<f32>();
        let result_bytes = result_data.bytes;
        let result_shape = result_data.shape;

        // Value at (5, 5) should be clamped to 1.0, not 2.0
        let idx = 0 * result_shape[1] * result_shape[2] * result_shape[3]
            + 0 * result_shape[2] * result_shape[3]
            + 5 * result_shape[3]
            + 5;
        let val: f32 =
            f32::from_le_bytes(result_bytes[idx * 4..(idx + 1) * 4].try_into().unwrap());
        assert!(
            val <= 1.0,
            "Overlapping Gaussians should be clamped to 1.0, got {}",
            val
        );
        assert!(
            val > 0.99,
            "Clamped peak should still be near 1.0, got {}",
            val
        );
    }

    #[test]
    fn test_gaussian_heatmap_values() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;

        // Single joint at center of a small heatmap
        let joints_data: Vec<f32> = vec![2.0, 2.0, 1.0];
        let joint_tensor =
            Tensor::<Backend, 1>::from_data(joints_data.as_slice(), &device).reshape([1, 1, 3]);
        let joint_positions = vec![joint_tensor];

        let heatmap_size = (5, 5);
        let sigma = 1.0;

        let result =
            generate_gaussian_heatmap::<Backend>(joint_positions, heatmap_size, sigma, &device);

        let result_data = result.clone().into_data().convert::<f32>();
        let result_bytes = result_data.bytes;
        let result_shape = result_data.shape;

        // Helper to get value at [b, j, y, x]
        let get_val = |b: usize, j: usize, y: usize, x: usize| -> f32 {
            let idx = b * result_shape[1] * result_shape[2] * result_shape[3]
                + j * result_shape[2] * result_shape[3]
                + y * result_shape[3]
                + x;
            f32::from_le_bytes(result_bytes[idx * 4..(idx + 1) * 4].try_into().unwrap())
        };

        // At the center (2, 2), value should be ~1.0
        assert!(
            get_val(0, 0, 2, 2) > 0.99,
            "Center value should be near 1.0, got {}",
            get_val(0, 0, 2, 2)
        );

        // At distance 1 from center, value should be exp(-0.5) ≈ 0.6065
        assert!(
            get_val(0, 0, 2, 3) > 0.6 && get_val(0, 0, 2, 3) < 0.62,
            "Near value should be ~exp(-0.5)≈0.6065, got {}",
            get_val(0, 0, 2, 3)
        );

        // At distance sqrt(2) from center (diagonal), value should be exp(-1) ≈ 0.3679
        assert!(
            get_val(0, 0, 3, 3) > 0.36 && get_val(0, 0, 3, 3) < 0.38,
            "Diagonal value should be ~exp(-1)≈0.3679, got {}",
            get_val(0, 0, 3, 3)
        );
    }

    #[test]
    fn test_gaussian_heatmap_empty_batch() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;

        // Empty batch (0 persons, 0 joints)
        // joint_positions is Vec<Tensor<B, 3>> where each tensor is [n_subject, n_joints, 3]
        let joint_tensor = Tensor::<Backend, 3>::zeros([0, 0, 3], &device);
        let joint_positions = vec![joint_tensor];

        let heatmap_size = (10, 10);
        let sigma = 1.0;

        let result =
            generate_gaussian_heatmap::<Backend>(joint_positions, heatmap_size, sigma, &device);

        // Shape should be [1, 0, 10, 10] (0 joints)
        assert_eq!(result.dims(), [1, 0, 10, 10]);
    }

    #[test]
    fn test_gaussian_heatmap_zero_persons_but_joints_defined() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;

        // Batch with 0 persons but 3 joints defined (edge case)
        // joint_positions is Vec<Tensor<B, 3>> where each tensor is [n_subject, n_joints, 3]
        let joint_tensor = Tensor::<Backend, 3>::zeros([0, 3, 3], &device);
        let joint_positions = vec![joint_tensor];

        let heatmap_size = (10, 10);
        let sigma = 1.0;

        let result =
            generate_gaussian_heatmap::<Backend>(joint_positions, heatmap_size, sigma, &device);

        // Shape should be [1, 3, 10, 10] (3 joints, all zero heatmaps since no persons)
        assert_eq!(result.dims(), [1, 3, 10, 10]);

        // All values should be 0
        let result_data = result.clone().into_data().convert::<f32>();
        let result_bytes = result_data.bytes;
        for byte in result_bytes.chunks(4) {
            let val: f32 = f32::from_le_bytes(byte.try_into().unwrap());
            assert_eq!(val, 0.0, "All values should be 0 for empty persons");
        }
    }

    #[test]
    fn test_gaussian_heatmap_multiple_batches_different_persons() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;

        // Multiple batches with different number of persons but same n_joints (3)
        // Batch 0: 2 persons, 3 joints each
        // Batch 1: 3 persons, 3 joints each
        let joints_data_0: Vec<f32> = vec![
            5.0, 5.0, 1.0, // person 0, joint 0 (x, y, visibility)
            10.0, 10.0, 1.0, // person 0, joint 1 (x, y, visibility)
            15.0, 15.0, 1.0, // person 0, joint 2 (x, y, visibility)
            20.0, 20.0, 1.0, // person 1, joint 0 (x, y, visibility)
            25.0, 25.0, 1.0, // person 1, joint 1 (x, y, visibility)
            30.0, 30.0, 1.0, // person 1, joint 2 (x, y, visibility)
        ];
        let joint_tensor_0 =
            Tensor::<Backend, 1>::from_data(joints_data_0.as_slice(), &device).reshape([2, 3, 3]);

        let joints_data_1: Vec<f32> = vec![
            35.0, 35.0, 1.0, // person 0, joint 0 (x, y, visibility)
            40.0, 40.0, 1.0, // person 0, joint 1 (x, y, visibility)
            45.0, 45.0, 1.0, // person 0, joint 2 (x, y, visibility)
            50.0, 50.0, 1.0, // person 1, joint 0 (x, y, visibility)
            55.0, 55.0, 1.0, // person 1, joint 1 (x, y, visibility)
            60.0, 60.0, 1.0, // person 1, joint 2 (x, y, visibility)
            65.0, 65.0, 1.0, // person 2, joint 0 (x, y, visibility)
            70.0, 70.0, 1.0, // person 2, joint 1 (x, y, visibility)
            75.0, 75.0, 1.0, // person 2, joint 2 (x, y, visibility)
        ];
        let joint_tensor_1 =
            Tensor::<Backend, 1>::from_data(joints_data_1.as_slice(), &device).reshape([3, 3, 3]);

        let joint_positions = vec![joint_tensor_0, joint_tensor_1];

        let heatmap_size = (100, 100);
        let sigma = 2.0;

        let result =
            generate_gaussian_heatmap::<Backend>(joint_positions, heatmap_size, sigma, &device);

        // Shape should be [2, 3, 100, 100] (2 batches, 3 joints, 100x100)
        assert_eq!(result.dims(), [2, 3, 100, 100]);

        // Verify peaks at correct positions
        let result_data = result.clone().into_data().convert::<f32>();
        let result_bytes = result_data.bytes;
        let result_shape = result_data.shape;

        let get_val = |b: usize, j: usize, y: usize, x: usize| -> f32 {
            let idx = b * result_shape[1] * result_shape[2] * result_shape[3]
                + j * result_shape[2] * result_shape[3]
                + y * result_shape[3]
                + x;
            f32::from_le_bytes(result_bytes[idx * 4..(idx + 1) * 4].try_into().unwrap())
        };

        // Batch 0, Joint 0: peaks from 2 persons at (5,5) and (20,20)
        assert!(
            get_val(0, 0, 5, 5) > 0.99,
            "Batch 0, Joint 0, Person 0 peak should be near 1.0"
        );
        assert!(
            get_val(0, 0, 20, 20) > 0.99,
            "Batch 0, Joint 0, Person 1 peak should be near 1.0"
        );

        // Batch 0, Joint 1: peaks from 2 persons at (10,10) and (25,25)
        assert!(
            get_val(0, 1, 10, 10) > 0.99,
            "Batch 0, Joint 1, Person 0 peak should be near 1.0"
        );
        assert!(
            get_val(0, 1, 25, 25) > 0.99,
            "Batch 0, Joint 1, Person 1 peak should be near 1.0"
        );

        // Batch 1, Joint 0: peaks from 3 persons at (35,35), (50,50), (65,65)
        assert!(
            get_val(1, 0, 35, 35) > 0.99,
            "Batch 1, Joint 0, Person 0 peak should be near 1.0"
        );
        assert!(
            get_val(1, 0, 50, 50) > 0.99,
            "Batch 1, Joint 0, Person 1 peak should be near 1.0"
        );
        assert!(
            get_val(1, 0, 65, 65) > 0.99,
            "Batch 1, Joint 0, Person 2 peak should be near 1.0"
        );
    }

    #[test]
    fn test_gaussian_heatmap_mixed_empty_and_nonempty_batches() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;

        // Mix of empty and non-empty batches
        // Batch 0: 1 person, 2 joints
        // Batch 1: 0 persons (empty)
        // Batch 2: 2 persons, 2 joints
        let joints_data_0: Vec<f32> = vec![
            5.0, 5.0, 1.0, // person 0, joint 0 (x, y, visibility)
            10.0, 10.0, 1.0, // person 0, joint 1 (x, y, visibility)
        ];
        let joint_tensor_0 =
            Tensor::<Backend, 1>::from_data(joints_data_0.as_slice(), &device).reshape([1, 2, 3]);

        let joint_tensor_1 = Tensor::<Backend, 3>::zeros([0, 2, 3], &device);

        let joints_data_2: Vec<f32> = vec![
            20.0, 20.0, 1.0, // person 0, joint 0 (x, y, visibility)
            25.0, 25.0, 1.0, // person 0, joint 1 (x, y, visibility)
            30.0, 30.0, 1.0, // person 1, joint 0 (x, y, visibility)
            35.0, 35.0, 1.0, // person 1, joint 1 (x, y, visibility)
        ];
        let joint_tensor_2 =
            Tensor::<Backend, 1>::from_data(joints_data_2.as_slice(), &device).reshape([2, 2, 3]);

        let joint_positions = vec![joint_tensor_0, joint_tensor_1, joint_tensor_2];

        let heatmap_size = (50, 50);
        let sigma = 2.0;

        let result =
            generate_gaussian_heatmap::<Backend>(joint_positions, heatmap_size, sigma, &device);

        // Shape should be [3, 2, 50, 50] (3 batches, 2 joints, 50x50)
        assert_eq!(result.dims(), [3, 2, 50, 50]);

        // Verify non-empty batches have correct peaks
        let result_data = result.clone().into_data().convert::<f32>();
        let result_bytes = result_data.bytes;
        let result_shape = result_data.shape;

        let get_val = |b: usize, j: usize, y: usize, x: usize| -> f32 {
            let idx = b * result_shape[1] * result_shape[2] * result_shape[3]
                + j * result_shape[2] * result_shape[3]
                + y * result_shape[3]
                + x;
            f32::from_le_bytes(result_bytes[idx * 4..(idx + 1) * 4].try_into().unwrap())
        };

        // Batch 0: non-empty
        assert!(
            get_val(0, 0, 5, 5) > 0.99,
            "Batch 0, Joint 0 peak should be near 1.0"
        );
        assert!(
            get_val(0, 1, 10, 10) > 0.99,
            "Batch 0, Joint 1 peak should be near 1.0"
        );

        // Batch 1: empty (all values should be 0)
        assert_eq!(get_val(1, 0, 25, 25), 0.0, "Batch 1 should be all zeros");

        // Batch 2: non-empty with 2 persons
        assert!(
            get_val(2, 0, 20, 20) > 0.99,
            "Batch 2, Joint 0, Person 0 peak should be near 1.0"
        );
        assert!(
            get_val(2, 0, 30, 30) > 0.99,
            "Batch 2, Joint 0, Person 1 peak should be near 1.0"
        );
    }

    #[test]
    fn test_gaussian_heatmap_single_batch_multiple_persons_multiple_joints() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;

        // Single batch with multiple persons and multiple joints
        // 3 persons, each with 4 joints
        let joints_data: Vec<f32> = vec![
            5.0, 5.0, 1.0, // person 0, joint 0 (x, y, visibility)
            10.0, 10.0, 1.0, // person 0, joint 1 (x, y, visibility)
            15.0, 15.0, 1.0, // person 0, joint 2 (x, y, visibility)
            20.0, 20.0, 1.0, // person 0, joint 3 (x, y, visibility)
            25.0, 25.0, 1.0, // person 1, joint 0 (x, y, visibility)
            30.0, 30.0, 1.0, // person 1, joint 1 (x, y, visibility)
            35.0, 35.0, 1.0, // person 1, joint 2 (x, y, visibility)
            40.0, 40.0, 1.0, // person 1, joint 3 (x, y, visibility)
            45.0, 45.0, 1.0, // person 2, joint 0 (x, y, visibility)
            50.0, 50.0, 1.0, // person 2, joint 1 (x, y, visibility)
            55.0, 55.0, 1.0, // person 2, joint 2 (x, y, visibility)
            60.0, 60.0, 1.0, // person 2, joint 3 (x, y, visibility)
        ];
        let joint_tensor =
            Tensor::<Backend, 1>::from_data(joints_data.as_slice(), &device).reshape([3, 4, 3]);
        let joint_positions = vec![joint_tensor];

        let heatmap_size = (100, 100);
        let sigma = 2.0;

        let result =
            generate_gaussian_heatmap::<Backend>(joint_positions, heatmap_size, sigma, &device);

        // Shape should be [1, 4, 100, 100] (1 batch, 4 joints, 100x100)
        assert_eq!(result.dims(), [1, 4, 100, 100]);

        // Verify peaks at correct positions for all joints
        let result_data = result.clone().into_data().convert::<f32>();
        let result_bytes = result_data.bytes;
        let result_shape = result_data.shape;

        let get_val = |b: usize, j: usize, y: usize, x: usize| -> f32 {
            let idx = b * result_shape[1] * result_shape[2] * result_shape[3]
                + j * result_shape[2] * result_shape[3]
                + y * result_shape[3]
                + x;
            f32::from_le_bytes(result_bytes[idx * 4..(idx + 1) * 4].try_into().unwrap())
        };

        // All 3 persons' joints should be summed in their respective channels
        // Joint 0: persons at (5,5), (25,25), (45,45)
        assert!(
            get_val(0, 0, 5, 5) > 0.99,
            "Joint 0, Person 0 peak should be near 1.0"
        );
        assert!(
            get_val(0, 0, 25, 25) > 0.99,
            "Joint 0, Person 1 peak should be near 1.0"
        );
        assert!(
            get_val(0, 0, 45, 45) > 0.99,
            "Joint 0, Person 2 peak should be near 1.0"
        );

        // Joint 1: persons at (10,10), (30,30), (50,50)
        assert!(
            get_val(0, 1, 10, 10) > 0.99,
            "Joint 1, Person 0 peak should be near 1.0"
        );
        assert!(
            get_val(0, 1, 30, 30) > 0.99,
            "Joint 1, Person 1 peak should be near 1.0"
        );
        assert!(
            get_val(0, 1, 50, 50) > 0.99,
            "Joint 1, Person 2 peak should be near 1.0"
        );

        // Joint 2: persons at (15,15), (35,35), (55,55)
        assert!(
            get_val(0, 2, 15, 15) > 0.99,
            "Joint 2, Person 0 peak should be near 1.0"
        );
        assert!(
            get_val(0, 2, 35, 35) > 0.99,
            "Joint 2, Person 1 peak should be near 1.0"
        );
        assert!(
            get_val(0, 2, 55, 55) > 0.99,
            "Joint 2, Person 2 peak should be near 1.0"
        );

        // Joint 3: persons at (20,20), (40,40), (60,60)
        assert!(
            get_val(0, 3, 20, 20) > 0.99,
            "Joint 3, Person 0 peak should be near 1.0"
        );
        assert!(
            get_val(0, 3, 40, 40) > 0.99,
            "Joint 3, Person 1 peak should be near 1.0"
        );
        assert!(
            get_val(0, 3, 60, 60) > 0.99,
            "Joint 3, Person 2 peak should be near 1.0"
        );
    }

    #[test]
    fn test_keypoint_2d_head() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let head: Keypoint2DHead<Backend> = Keypoint2DHeadConfig::new(384, 22).init(&device);
        let class_token = Tensor::random(
            [2, 1, 384],
            burn::tensor::Distribution::Normal(1., 1.),
            &device,
        );
        let register_tokens = Tensor::random(
            [2, 4, 384],
            burn::tensor::Distribution::Normal(1., 1.),
            &device,
        );
        let patch_tokens = Tensor::random(
            [2, 14, 14, 384],
            burn::tensor::Distribution::Normal(1., 1.),
            &device,
        );
        let backbone_output = DINOv3Output {
            class_token,
            register_tokens,
            patch_tokens,
        };
        let output = head.forward(backbone_output);
        assert!(output.shape() == Shape::new([2, 25, 56, 56]));
    }

    // ============================================
    // Tests for extract_keypoints_multi_subject
    // ============================================

    /// Test that the FIXED implementation correctly finds multiple keypoints above threshold.
    /// Output format is [n_detections, 4] where each row is (joint_id, x, y, confidence)
    #[test]
    fn test_extract_keypoints_multi_subject_finds_multiple_peaks() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;

        // Create heatmaps with TWO clear peaks above threshold for the same joint
        // Shape: [1, 1, 10, 10] (batch=1, n_joints=1, height=10, width=10)
        let mut heatmap_data = vec![0.0f32; 10 * 10];

        // Set two peaks: at (2, 2) and (7, 7), both with value 0.9 (above default threshold of 0.75)
        heatmap_data[2 * 10 + 2] = 0.9; // First peak
        heatmap_data[7 * 10 + 7] = 0.9; // Second peak

        let heatmap = Tensor::<Backend, 1>::from_data(heatmap_data.as_slice(), &device)
            .reshape([1, 1, 10, 10]);

        let results = extract_keypoints_multi_subject(
            &heatmap,
            None::<&Tensor<Backend, 4>>,
            None,
            None,
            &device,
        );

        // After fixing: should return 2 detections for the 2 peaks
        assert_eq!(
            results.len(),
            1,
            "Should return one result per batch element"
        );

        // The result should have shape [n_detections, 4] with n_detections = 2
        // Each row is (joint_id, x, y, confidence)
        let result = &results[0];
        assert_eq!(
            result.shape(),
            Shape::new([2, 4]),
            "Should find 2 detections for 2 peaks"
        );

        // Extract the detections and verify they are at the correct positions
        let result_data = result.clone().into_data().convert::<f32>();
        let result_bytes = result_data.bytes;

        // Check first detection (should be near (0, 2, 2) since joint_id=0)
        let joint_id1: f32 = f32::from_le_bytes(result_bytes[0..4].try_into().unwrap());
        let x1: f32 = f32::from_le_bytes(result_bytes[4..8].try_into().unwrap());
        let y1: f32 = f32::from_le_bytes(result_bytes[8..12].try_into().unwrap());
        let conf1: f32 = f32::from_le_bytes(result_bytes[12..16].try_into().unwrap());

        assert!(
            joint_id1 == 0.0,
            "First detection joint_id should be 0, got {}",
            joint_id1
        );
        assert!(
            x1 > 1.5 && x1 < 2.5,
            "First detection X should be near 2, got {}",
            x1
        );
        assert!(
            y1 > 1.5 && y1 < 2.5,
            "First detection Y should be near 2, got {}",
            y1
        );
        assert!(
            conf1 > 0.85,
            "First detection confidence should be near 0.9, got {}",
            conf1
        );

        // Check second detection (should be near (0, 7, 7) since joint_id=0)
        let joint_id2: f32 = f32::from_le_bytes(result_bytes[16..20].try_into().unwrap());
        let x2: f32 = f32::from_le_bytes(result_bytes[20..24].try_into().unwrap());
        let y2: f32 = f32::from_le_bytes(result_bytes[24..28].try_into().unwrap());
        let conf2: f32 = f32::from_le_bytes(result_bytes[28..32].try_into().unwrap());

        assert!(
            joint_id2 == 0.0,
            "Second detection joint_id should be 0, got {}",
            joint_id2
        );
        assert!(
            x2 > 6.5 && x2 < 7.5,
            "Second detection X should be near 7, got {}",
            x2
        );
        assert!(
            y2 > 6.5 && y2 < 7.5,
            "Second detection Y should be near 7, got {}",
            y2
        );
        assert!(
            conf2 > 0.85,
            "Second detection confidence should be near 0.9, got {}",
            conf2
        );
    }

    /// Test that the fixed implementation finds all local maxima above threshold.
    /// With a heatmap where all values are the same (0.8), there should be NO local maxima
    /// because no pixel is strictly greater than all its neighbors.
    #[test]
    fn test_extract_keypoints_multi_subject_no_local_maxima_when_plateau() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;

        // Create a heatmap where ALL values are the same (0.8)
        // No pixel is strictly greater than its neighbors, so no local maxima
        let heatmap_data = vec![0.8f32; 5 * 5];

        let heatmap =
            Tensor::<Backend, 1>::from_data(heatmap_data.as_slice(), &device).reshape([1, 1, 5, 5]);

        let results = extract_keypoints_multi_subject(
            &heatmap,
            None::<&Tensor<Backend, 4>>,
            None,
            Some(0.75),
            &device,
        );

        // With all equal values, there should be no local maxima
        assert_eq!(
            results.len(),
            1,
            "Should return one result per batch element"
        );
        assert_eq!(
            results[0].shape(),
            Shape::new([0, 4]),
            "Should have no detections - no local maxima in plateau"
        );
    }

    /// Test with a single clear peak.
    #[test]
    fn test_extract_keypoints_multi_subject_single_peak() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;

        // Create a simple 5x5 heatmap with one clear peak
        let mut data = vec![0.1f32; 25];
        data[2 * 5 + 2] = 0.9; // Peak at center (2,2)

        let heatmap =
            Tensor::<Backend, 1>::from_data(data.as_slice(), &device).reshape([1, 1, 5, 5]);

        let results = extract_keypoints_multi_subject(
            &heatmap,
            None::<&Tensor<Backend, 4>>,
            None,
            Some(0.5),
            &device,
        );

        assert_eq!(
            results.len(),
            1,
            "Should return one result per batch element"
        );

        let result = &results[0];
        assert_eq!(
            result.shape(),
            Shape::new([1, 4]),
            "Should find exactly 1 detection"
        );

        // Extract the detection and verify it's at the correct position
        // Format is (joint_id, x, y, confidence)
        let result_data = result.clone().into_data().convert::<f32>();
        let result_bytes = result_data.bytes;

        let joint_id: f32 = f32::from_le_bytes(result_bytes[0..4].try_into().unwrap());
        let x: f32 = f32::from_le_bytes(result_bytes[4..8].try_into().unwrap());
        let y: f32 = f32::from_le_bytes(result_bytes[8..12].try_into().unwrap());
        let conf: f32 = f32::from_le_bytes(result_bytes[12..16].try_into().unwrap());

        assert!(joint_id == 0.0, "joint_id should be 0, got {}", joint_id);
        assert!(x > 1.5 && x < 2.5, "X should be close to 2, got {}", x);
        assert!(y > 1.5 && y < 2.5, "Y should be close to 2, got {}", y);
        assert!(
            conf > 0.85,
            "Confidence should be close to 0.9, got {}",
            conf
        );
    }

    /// Test threshold filtering - values below threshold should be excluded.
    #[test]
    fn test_extract_keypoints_multi_subject_threshold_filtering() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;

        // Create a heatmap with a peak below threshold
        let mut data = vec![0.1f32; 25];
        data[2 * 5 + 2] = 0.6; // Peak at center (2,2) but below threshold of 0.75

        let heatmap =
            Tensor::<Backend, 1>::from_data(data.as_slice(), &device).reshape([1, 1, 5, 5]);

        let results = extract_keypoints_multi_subject(
            &heatmap,
            None::<&Tensor<Backend, 4>>,
            None,
            Some(0.75),
            &device,
        );

        assert_eq!(
            results.len(),
            1,
            "Should return one result per batch element"
        );

        // Should have no detections because the peak is below threshold
        assert_eq!(
            results[0].shape(),
            Shape::new([0, 4]),
            "Should have no detections - peak below threshold"
        );
    }

    // ============================================
    // Tests for center heatmap generation
    // ============================================

    #[test]
    fn test_generate_center_heatmap_single_subject() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;

        // 1 subject, 3 joints: center = mean of (2,2), (8,8), (10,4) = (6.667, 4.667)
        let joints_data: Vec<f32> = vec![
            2.0, 2.0, 1.0,
            8.0, 8.0, 1.0,
            10.0, 4.0, 1.0,
        ];
        let joint_tensor =
            Tensor::<Backend, 1>::from_data(joints_data.as_slice(), &device).reshape([1, 3, 3]);
        let joint_positions = vec![joint_tensor];

        let heatmap_size = (20, 20);
        let sigma = 2.0;

        let result =
            generate_center_heatmap::<Backend>(joint_positions, heatmap_size, sigma, &device);

        assert_eq!(result.dims(), [1, 1, 20, 20]);

        let result_data = result.into_data().to_vec::<f32>().unwrap();
        let val_at_center = result_data[5 * 20 + 7]; // y=5, x=7
        assert!(val_at_center > 0.9, "Center peak should be near 1.0, got {}", val_at_center);
    }

    #[test]
    fn test_generate_center_heatmap_two_subjects() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;

        let joints_data: Vec<f32> = vec![
            2.0, 2.0, 1.0,
            4.0, 4.0, 1.0,
            15.0, 15.0, 1.0,
            17.0, 17.0, 1.0,
        ];
        let joint_tensor =
            Tensor::<Backend, 1>::from_data(joints_data.as_slice(), &device).reshape([2, 2, 3]);
        let joint_positions = vec![joint_tensor];

        let result =
            generate_center_heatmap::<Backend>(joint_positions, (20, 20), 1.5, &device);

        let result_data = result.into_data().to_vec::<f32>().unwrap();
        let val_a = result_data[3 * 20 + 3];
        let val_b = result_data[16 * 20 + 16];
        assert!(val_a > 0.9, "Center A peak should be near 1.0, got {}", val_a);
        assert!(val_b > 0.9, "Center B peak should be near 1.0, got {}", val_b);
    }

    #[test]
    fn test_generate_center_heatmap_occluded_keypoints() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;

        let joints_data: Vec<f32> = vec![
            2.0, 2.0, 1.0,
            8.0, 8.0, 1.0,
            10.0, 4.0, 0.0,
        ];
        let joint_tensor =
            Tensor::<Backend, 1>::from_data(joints_data.as_slice(), &device).reshape([1, 3, 3]);
        let joint_positions = vec![joint_tensor];

        let result =
            generate_center_heatmap::<Backend>(joint_positions, (20, 20), 2.0, &device);

        let result_data = result.into_data().to_vec::<f32>().unwrap();
        let val = result_data[5 * 20 + 5];
        assert!(val > 0.9, "Center peak at (5,5) should be near 1.0, got {}", val);
    }

    // ============================================
    // Tests for offset maps (keypoint->center direction)
    // ============================================

    #[test]
    fn test_generate_offset_maps_channel_layout() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;

        let joints_data: Vec<f32> = vec![
            2.0, 2.0, 1.0,
            5.0, 5.0, 1.0,
            8.0, 8.0, 1.0,
        ];
        let joint_tensor =
            Tensor::<Backend, 1>::from_data(joints_data.as_slice(), &device).reshape([1, 3, 3]);
        let joint_positions = vec![joint_tensor];

        let (offset_maps, offset_weights) =
            generate_offset_maps::<Backend>(joint_positions, (10, 10), 1.5, &device);

        // 2 shared offset channels (dx, dy)
        assert_eq!(offset_maps.dims(), [1, 2, 10, 10]);
        // 1 weight channel (summed per-keypoint adaptive-sigma Gaussians)
        assert_eq!(offset_weights.dims(), [1, 1, 10, 10]);
    }

    #[test]
    fn test_generate_offset_maps_correct_offsets() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;

        // 3 joints at (4,4), (10,10), (16,16) -> center = (10, 10)
        let joints_data: Vec<f32> = vec![
            4.0, 4.0, 1.0,
            10.0, 10.0, 1.0,
            16.0, 16.0, 1.0,
        ];
        let joint_tensor =
            Tensor::<Backend, 1>::from_data(joints_data.as_slice(), &device).reshape([1, 3, 3]);
        let joint_positions = vec![joint_tensor];

        let (offset_maps, offset_weights) =
            generate_offset_maps::<Backend>(joint_positions, (20, 20), 2.0, &device);

        let offset_data = offset_maps.into_data().to_vec::<f32>().unwrap();
        let weight_data = offset_weights.into_data().to_vec::<f32>().unwrap();
        let hw = 20 * 20;

        // Center = (10, 10). Offset at any pixel = (center - pixel) / dims (keypoint->center)
        // At pixel (10, 10) = center, offset = (0, 0)
        let pix_center = 10 * 20 + 10;
        let dx_center = offset_data[0 * hw + pix_center];
        let dy_center = offset_data[1 * hw + pix_center];
        assert!(dx_center.abs() < 1e-4, "At center, dx should be 0, got {}", dx_center);
        assert!(dy_center.abs() < 1e-4, "At center, dy should be 0, got {}", dy_center);

        // At pixel (4, 4) (a keypoint position), offset = (10 - 4) / 20 = 0.3
        let pix_kp0 = 4 * 20 + 4;
        let dx0 = offset_data[0 * hw + pix_kp0];
        let dy0 = offset_data[1 * hw + pix_kp0];
        assert!((dx0 - (10.0 - 4.0) / 20.0).abs() < 1e-4, "At kp0, dx should be 0.3, got {}", dx0);
        assert!((dy0 - (10.0 - 4.0) / 20.0).abs() < 1e-4, "At kp0, dy should be 0.3, got {}", dy0);

        // Weight at keypoint position should be > 0
        assert!(weight_data[pix_kp0] > 0.0, "Weight at kp0 should be > 0");
    }

    #[test]
    fn test_generate_offset_maps_multi_subject() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;

        // 2 subjects, 2 joints each:
        // Subject A: joints (5,5), (8,8) -> center = (6.5, 6.5)
        // Subject B: joints (12,12), (15,15) -> center = (13.5, 13.5)
        let joints_data: Vec<f32> = vec![
            5.0, 5.0, 1.0,
            8.0, 8.0, 1.0,
            12.0, 12.0, 1.0,
            15.0, 15.0, 1.0,
        ];
        let joint_tensor =
            Tensor::<Backend, 1>::from_data(joints_data.as_slice(), &device).reshape([2, 2, 3]);
        let joint_positions = vec![joint_tensor];

        let (offset_maps, offset_weights) =
            generate_offset_maps::<Backend>(joint_positions, (20, 20), 2.0, &device);

        let offset_data = offset_maps.into_data().to_vec::<f32>().unwrap();
        let weight_data = offset_weights.into_data().to_vec::<f32>().unwrap();
        let hw = 20 * 20;

        // At subject A's keypoint (5, 5): offset = (6.5 - 5) / 20 = 0.075
        let pix_a = 5 * 20 + 5;
        assert!(weight_data[pix_a] > 0.0, "Weight at subject A keypoint should be > 0");
        let dx_a = offset_data[0 * hw + pix_a];
        let dy_a = offset_data[1 * hw + pix_a];
        assert!((dx_a - (6.5 - 5.0) / 20.0).abs() < 1e-4, "Subject A dx at kp: got {}", dx_a);
        assert!((dy_a - (6.5 - 5.0) / 20.0).abs() < 1e-4, "Subject A dy at kp: got {}", dy_a);

        // At subject B's keypoint (12, 12): offset = (13.5 - 12) / 20 = 0.075
        let pix_b = 12 * 20 + 12;
        assert!(weight_data[pix_b] > 0.0, "Weight at subject B keypoint should be > 0");
        let dx_b = offset_data[0 * hw + pix_b];
        let dy_b = offset_data[1 * hw + pix_b];
        assert!((dx_b - (13.5 - 12.0) / 20.0).abs() < 1e-4, "Subject B dx at kp: got {}", dx_b);
        assert!((dy_b - (13.5 - 12.0) / 20.0).abs() < 1e-4, "Subject B dy at kp: got {}", dy_b);
    }

    #[test]
    fn test_generate_offset_maps_occluded_keypoint() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;

        // 3 joints: (4,4) visible, (10,10) occluded, (16,16) visible
        // Center = mean of visible = (10, 10)
        let joints_data: Vec<f32> = vec![
            4.0, 4.0, 1.0,
            10.0, 10.0, 0.0,
            16.0, 16.0, 1.0,
        ];
        let joint_tensor =
            Tensor::<Backend, 1>::from_data(joints_data.as_slice(), &device).reshape([1, 3, 3]);
        let joint_positions = vec![joint_tensor];

        let (offset_maps, offset_weights) =
            generate_offset_maps::<Backend>(joint_positions, (20, 20), 2.0, &device);

        let offset_data = offset_maps.into_data().to_vec::<f32>().unwrap();
        let weight_data = offset_weights.into_data().to_vec::<f32>().unwrap();
        let hw = 20 * 20;

        // Weight at visible keypoint (4,4) should be > 0
        let pix_kp0 = 4 * 20 + 4;
        assert!(weight_data[pix_kp0] > 0.0, "Weight at visible kp0 should be > 0");

        // Weight at occluded keypoint (10,10) should still be > 0 because
        // nearby visible keypoints (4,4) and (16,16) have adaptive-sigma Gaussians
        // that may extend to (10,10). But the center is at (10,10), so offset = 0 there.
        let pix_occluded = 10 * 20 + 10;
        let dx = offset_data[0 * hw + pix_occluded];
        let dy = offset_data[1 * hw + pix_occluded];
        // If there's weight, the offset should be (center - pixel)/dims = 0 at center
        if weight_data[pix_occluded] > 0.0 {
            assert!(dx.abs() < 1e-4, "At center, dx should be 0, got {}", dx);
            assert!(dy.abs() < 1e-4, "At center, dy should be 0, got {}", dy);
        }
    }

    // ============================================
    // Tests for multi_subject_inference (hybrid: center heatmap + keypoint->center offsets)
    // ============================================

    /// Helper: build model output for multi_subject_inference tests.
    /// Creates keypoint heatmaps, center heatmap, and shared 2-channel offset maps.
    /// Offsets at each keypoint position point toward the subject's center.
    fn build_test_output(
        device: &burn::backend::libtorch::LibTorchDevice,
        n_keypoints: usize,
        height: usize,
        width: usize,
        subjects: &[((f32, f32), Vec<(f32, f32)>)],
    ) -> Tensor<Backend, 4> {
        let total_channels = n_keypoints + 3;
        let mut output_data = vec![0.0f32; total_channels * height * width];
        let idx = |c: usize, y: usize, x: usize| c * height * width + y * width + x;
        let sigma = 1.0f32;

        // Keypoint heatmaps: Gaussian at each keypoint position
        for (_, kps) in subjects {
            for (j, &(kx, ky)) in kps.iter().enumerate() {
                if j >= n_keypoints { break; }
                for y in 0..height {
                    for x in 0..width {
                        let dx = x as f32 - kx;
                        let dy = y as f32 - ky;
                        output_data[idx(j, y, x)] += (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp();
                    }
                }
            }
        }

        // Center heatmap: Gaussian at each subject's center
        for &(center, _) in subjects {
            for y in 0..height {
                for x in 0..width {
                    let dx = x as f32 - center.0;
                    let dy = y as f32 - center.1;
                    output_data[idx(n_keypoints, y, x)] += (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp();
                }
            }
        }

        // Shared 2-channel offset: at each keypoint position, offset = (center - keypoint) / dims
        // Channel n_kp+1 = dx, channel n_kp+2 = dy
        for &(center, ref kps) in subjects {
            for (j, &(kx, ky)) in kps.iter().enumerate() {
                if j >= n_keypoints { break; }
                let kxi = kx.round().clamp(0.0, (width - 1) as f32) as usize;
                let kyi = ky.round().clamp(0.0, (height - 1) as f32) as usize;
                // Set offset at the keypoint position and in a small neighborhood
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let x = (kxi as i32 + dx).clamp(0, width as i32 - 1) as usize;
                        let y = (kyi as i32 + dy).clamp(0, height as i32 - 1) as usize;
                        output_data[idx(n_keypoints + 1, y, x)] = (center.0 - kx) / width as f32;
                        output_data[idx(n_keypoints + 2, y, x)] = (center.1 - ky) / height as f32;
                    }
                }
            }
        }

        Tensor::<Backend, 1>::from_data(output_data.as_slice(), device)
            .reshape([1, total_channels, height, width])
    }

    #[test]
    fn test_multi_subject_inference_two_subjects() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let n_keypoints = 4;
        let height = 20usize;
        let width = 20usize;

        let subjects = vec![
            ((5.0, 5.0), vec![(3.0, 3.0), (7.0, 7.0), (4.0, 6.0), (6.0, 4.0)]),
            ((15.0, 15.0), vec![(13.0, 13.0), (17.0, 17.0), (14.0, 16.0), (16.0, 14.0)]),
        ];

        let model_output = build_test_output(&device, n_keypoints, height, width, &subjects);
        let all_poses = multi_subject_inference(&model_output, n_keypoints, 0.5, 0.5, &device);

        assert_eq!(all_poses.len(), 1);
        let poses = &all_poses[0];
        assert_eq!(poses.len(), 2, "Should detect 2 subjects, got {}", poses.len());

        // Each subject should have keypoints detected
        for (i, pose) in poses.iter().enumerate() {
            let count = pose.keypoints.iter().filter(|kp| kp[2] > 0.0).count();
            assert!(count > 0, "Subject {} should have visible keypoints", i);
        }
    }

    #[test]
    fn test_multi_subject_inference_three_subjects() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let n_keypoints = 4;
        let height = 30usize;
        let width = 30usize;

        let subjects = vec![
            ((5.0, 5.0), vec![(3.0, 3.0), (7.0, 7.0), (5.0, 2.0), (6.0, 6.0)]),
            ((15.0, 15.0), vec![(13.0, 13.0), (17.0, 17.0), (15.0, 12.0), (16.0, 16.0)]),
            ((25.0, 25.0), vec![(23.0, 23.0), (27.0, 27.0), (25.0, 22.0), (26.0, 26.0)]),
        ];

        let model_output = build_test_output(&device, n_keypoints, height, width, &subjects);
        let all_poses = multi_subject_inference(&model_output, n_keypoints, 0.5, 0.5, &device);

        assert_eq!(all_poses.len(), 1);
        let poses = &all_poses[0];
        assert_eq!(poses.len(), 3, "Should detect 3 subjects, got {}", poses.len());

        for (i, pose) in poses.iter().enumerate() {
            let count = pose.keypoints.iter().filter(|kp| kp[2] > 0.0).count();
            assert!(count > 0, "Subject {} should have visible keypoints", i);
        }
    }

    #[test]
    fn test_multi_subject_inference_single_subject() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let n_keypoints = 4;
        let height = 20usize;
        let width = 20usize;

        let subjects = vec![
            ((10.0, 10.0), vec![(6.0, 6.0), (8.0, 8.0), (12.0, 12.0), (14.0, 14.0)]),
        ];

        let model_output = build_test_output(&device, n_keypoints, height, width, &subjects);
        let all_poses = multi_subject_inference(&model_output, n_keypoints, 0.5, 0.5, &device);

        assert_eq!(all_poses.len(), 1);
        let poses = &all_poses[0];
        assert_eq!(poses.len(), 1, "Should detect 1 subject, got {}", poses.len());

        let count = poses[0].keypoints.iter().filter(|kp| kp[2] > 0.0).count();
        assert!(count > 0, "Subject should have visible keypoints");
    }

    #[test]
    fn test_multi_subject_inference_filters_low_confidence_centers() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let n_keypoints = 4;
        let height = 30usize;
        let width = 30usize;

        let subjects = vec![
            ((10.0, 10.0), vec![(8.0, 8.0), (12.0, 12.0), (10.0, 7.0), (11.0, 13.0)]),
        ];

        let model_output = build_test_output(&device, n_keypoints, height, width, &subjects);

        // Add a weak spurious center peak at (25, 25) directly in the output data
        let mut output_data = model_output.clone().into_data().to_vec::<f32>().unwrap();
        let total_channels = n_keypoints + 3;
        let idx = |c: usize, y: usize, x: usize| c * height * width + y * width + x;
        let sigma = 1.0f32;
        for y in 0..height {
            for x in 0..width {
                let dx = x as f32 - 25.0;
                let dy = y as f32 - 25.0;
                output_data[idx(n_keypoints, y, x)] += 0.3 * (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp();
            }
        }
        let model_output = Tensor::<Backend, 1>::from_data(output_data.as_slice(), &device)
            .reshape([1, total_channels, height, width]);

        let all_poses = multi_subject_inference(&model_output, n_keypoints, 0.5, 0.5, &device);

        assert_eq!(all_poses.len(), 1);
        let poses = &all_poses[0];
        // The weak spurious center at 0.3 * exp(...) has max value 0.3 < threshold 0.5, so it's filtered
        assert_eq!(poses.len(), 1, "Should detect 1 subject (spurious filtered), got {}", poses.len());

        let count = poses[0].keypoints.iter().filter(|kp| kp[2] > 0.0).count();
        assert!(count > 0, "Subject should have visible keypoints");
    }
}
