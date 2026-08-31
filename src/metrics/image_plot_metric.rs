//! Visualization metric.
//!
//! Renders predicted poses (via multi-subject inference) and ground-truth
//! poses onto the input images and serializes the result as a Burn metric,
//! so training runs can inspect qualitative progress over time.

use std::{path::PathBuf, sync::Arc};

use burn::{
    prelude::*,
    train::metric::{Metric, MetricAttributes, MetricMetadata, SerializedEntry},
};

use image::{DynamicImage, Rgb, RgbImage};

use crate::models::heads::keypoint2d_head::multi_subject_inference;

/// Input for the ImagePlotMetric
pub struct ImagePlotInput<B: Backend> {
    pub predictions: Tensor<B, 4>, // [batch, n_kp+3, height, width] - full model output (n_kp keypoint + 1 center + 2 offset channels)
    pub targets: Tensor<B, 4>,     // [batch, n_joints, height, width] - target heatmaps
    pub images: Option<Tensor<B, 4>>, // [batch, 3, height, width] - normalized images
    pub pose_2d: Option<Tensor<B, 4>>, // [batch, max_subjects, n_joints, 3] - ground truth poses (x, y, visibility)
    pub skeleton: &'static [(usize, usize)],
}

/// Skeleton connections for Horse10 keypoints
/// Defines which joints should be connected with lines
pub const HORSE10_SKELETON: &[(usize, usize)] = &[
    (0, 1),   // nose -> eye
    (1, 12),  // eye -> wither
    (12, 16), // wither -> hip
    (16, 21), // hip -> ischium
    (16, 17), // hip -> stifle
    (8, 2),   // shoulder -> near_knee
    (2, 3),   // near_knee -> near_front_fetlock
    (3, 4),   // near_front_fetlock -> near_front_foot
    (8, 5),   // shoulder -> off_knee
    (5, 6),   // off_knee -> off_front_fetlock
    (6, 7),   // off_front_fetlock -> off_front_foot
    (8, 9),   // shoulder -> mid_shoulder
    (10, 11), // elbow -> girth
    (11, 17), // girth -> stifle
    (13, 14), // near_hind_hock -> near_hind_fetlock
    (14, 15), // near_hind_fetlock -> near_hind_foot
    (17, 18), // stifle -> off_hind_hock
    (17, 13), // stifle -> near_hind_hock
    (21, 17), // ischium -> stifle
    (18, 19), // off_hind_hock -> off_hind_fetlock
    (19, 20), // off_hind_fetlock -> off_hind_foot
    (8, 10),  // shoulder -> elbow
    (9, 12),  // mid_shoulder -> wither
];

/// Draw keypoints on an image with optional thresholding.
/// If threshold is Some, keypoints are expected to be [x, y, score] and only those
/// with score >= threshold will be drawn.
pub fn draw_keypoints(
    image: &mut RgbImage,
    keypoints: &[[f32; 3]],
    color: [u8; 3],
    radius: i32,
    threshold: Option<f32>,
) {
    for &[x, y, score] in keypoints {
        if let Some(thresh) = threshold {
            if score < thresh {
                continue;
            }
        }

        let x = x.clamp(0.0, image.width() as f32 - 1.0);
        let y = y.clamp(0.0, image.height() as f32 - 1.0);

        for dy in -radius..=radius {
            for dx in -radius..=radius {
                let dist_sq = dx * dx + dy * dy;
                if dist_sq <= radius * radius {
                    let px = (x.round() as i32 + dx).clamp(0, image.width() as i32 - 1) as u32;
                    let py = (y.round() as i32 + dy).clamp(0, image.height() as i32 - 1) as u32;
                    image.put_pixel(px, py, Rgb(color));
                }
            }
        }
    }
}

/// Draw keypoints as cross (X) marks on an image with optional thresholding.
/// If threshold is Some, keypoints are expected to be [x, y, score] and only those
/// with score >= threshold will be drawn.
pub fn draw_cross_keypoints(
    image: &mut RgbImage,
    keypoints: &[[f32; 3]],
    color: [u8; 3],
    radius: i32,
    threshold: Option<f32>,
) {
    for &[x, y, score] in keypoints {
        if let Some(thresh) = threshold {
            if score < thresh {
                continue;
            }
        }

        let cx = x.round() as f32;
        let cy = y.round() as f32;
        let r = radius as f32;

        // Draw two diagonal lines forming an X
        draw_line(image, [cx - r, cy - r], [cx + r, cy + r], color);
        draw_line(image, [cx - r, cy + r], [cx + r, cy - r], color);
    }
}

/// Draw skeleton lines between keypoints with optional thresholding.
/// If threshold is Some, keypoints are expected to be [x, y, score] and only lines
/// where both endpoints have score >= threshold will be drawn.
pub fn draw_skeleton(
    image: &mut RgbImage,
    keypoints: &[[f32; 3]],
    color: [u8; 3],
    threshold: Option<f32>,
    skeleton: &[(usize, usize)],
) {
    for &(start_idx, end_idx) in skeleton {
        let start = keypoints[start_idx];
        let end = keypoints[end_idx];

        if let Some(thresh) = threshold {
            if start[2] < thresh || end[2] < thresh {
                continue;
            }
        } else {
            if start[0] <= 0.0 || start[1] <= 0.0 || end[0] <= 0.0 || end[1] <= 0.0 {
                continue;
            }
        }

        draw_line(image, [start[0], start[1]], [end[0], end[1]], color);
    }
}

/// Draw a line between two points using Bresenham's algorithm.
pub fn draw_line(image: &mut RgbImage, start: [f32; 2], end: [f32; 2], color: [u8; 3]) {
    let x0 = start[0].round() as i32;
    let y0 = start[1].round() as i32;
    let x1 = end[0].round() as i32;
    let y1 = end[1].round() as i32;

    let dx = (x1 - x0).abs();
    let dy = (y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };

    let mut err = dx - dy;
    let mut x = x0;
    let mut y = y0;

    loop {
        if x >= 0 && x < image.width() as i32 && y >= 0 && y < image.height() as i32 {
            image.put_pixel(x as u32, y as u32, Rgb(color));
        }

        if x == x1 && y == y1 {
            break;
        }

        let e2 = 2 * err;
        if e2 > -dy {
            err -= dy;
            x += sx;
        }
        if e2 < dx {
            err += dx;
            y += sy;
        }
    }
}

/// Draw a dashed line between two points using Bresenham's algorithm.
/// Draws `dash_length` pixels, then skips `dash_length` pixels, repeating.
pub fn draw_dashed_line(
    image: &mut RgbImage,
    start: [f32; 2],
    end: [f32; 2],
    color: [u8; 3],
    dash_length: usize,
) {
    let x0 = start[0].round() as i32;
    let y0 = start[1].round() as i32;
    let x1 = end[0].round() as i32;
    let y1 = end[1].round() as i32;

    let dx = (x1 - x0).abs();
    let dy = (y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };

    let mut err = dx - dy;
    let mut x = x0;
    let mut y = y0;
    let mut step_count = 0usize;

    loop {
        if (step_count / dash_length.max(1)) % 2 == 0 {
            if x >= 0 && x < image.width() as i32 && y >= 0 && y < image.height() as i32 {
                image.put_pixel(x as u32, y as u32, Rgb(color));
            }
        }

        if x == x1 && y == y1 {
            break;
        }

        let e2 = 2 * err;
        if e2 > -dy {
            err -= dy;
            x += sx;
        }
        if e2 < dx {
            err += dx;
            y += sy;
        }
        step_count += 1;
    }
}

/// Draw dashed skeleton lines between keypoints with optional thresholding.
/// If threshold is Some, keypoints are expected to be [x, y, score] and only lines
/// where both endpoints have score >= threshold will be drawn.
pub fn draw_dashed_skeleton(
    image: &mut RgbImage,
    keypoints: &[[f32; 3]],
    color: [u8; 3],
    threshold: Option<f32>,
    skeleton: &[(usize, usize)],
    dash_length: usize,
) {
    for &(start_idx, end_idx) in skeleton {
        let start = keypoints[start_idx];
        let end = keypoints[end_idx];

        if let Some(thresh) = threshold {
            if start[2] < thresh || end[2] < thresh {
                continue;
            }
        } else {
            if start[0] <= 0.0 || start[1] <= 0.0 || end[0] <= 0.0 || end[1] <= 0.0 {
                continue;
            }
        }

        draw_dashed_line(image, [start[0], start[1]], [end[0], end[1]], color, dash_length);
    }
}
/// Burn metric that periodically saves pose-estimation visualization plots.
#[derive(Clone, Debug)]
pub struct ImagePlotMetric<B: Backend> {
    name: Arc<String>,
    save_interval: usize,      // Save every nth batch
    artifact_dir: PathBuf,     // Base artifact directory
    counter: usize,            // Internal counter for tracking batches
    current_epoch: usize,      // Track current epoch
    phase: String,             // "train" or "val" - explicitly set at creation
    visibility_threshold: f32, // Threshold for ground truth visibility (default 0.5)
    confidence_threshold: f32, // Threshold for predicted keypoint confidence (default 0.5)
    center_threshold: f32,   // Threshold for center heatmap detection (default 0.5)
    _b: std::marker::PhantomData<B>,
}

impl<B: Backend> ImagePlotMetric<B> {
    /// Create a new ImagePlotMetric
    ///
    /// # Arguments
    /// * `save_interval` - Save images every nth batch
    /// * `artifact_dir` - Base directory to save images
    /// * `image_size` - Size of the images (height, width)
    /// * `phase` - Phase name, typically "train" or "val"
    /// * `visibility_threshold` - Threshold for ground truth visibility (default 0.5)
    /// * `confidence_threshold` - Threshold for predicted keypoint confidence (default 0.5)
    pub fn new(save_interval: usize, artifact_dir: PathBuf, phase: &str) -> Self {
        Self {
            name: Arc::new("image_plot".to_string()),
            save_interval,
            artifact_dir,
            counter: 0,
            current_epoch: 0,
            phase: phase.to_string(),
            visibility_threshold: 0.5,
            confidence_threshold: 0.5,
            center_threshold: 0.5,
            _b: std::marker::PhantomData,
        }
    }

    /// Create a new ImagePlotMetric with custom thresholds
    ///
    /// # Arguments
    /// * `save_interval` - Save images every nth batch
    /// * `artifact_dir` - Base directory to save images
    /// * `image_size` - Size of the images (height, width)
    /// * `phase` - Phase name, typically "train" or "val"
    /// * `visibility_threshold` - Threshold for ground truth visibility
    /// * `confidence_threshold` - Threshold for predicted keypoint confidence
    /// * `center_threshold` - Threshold for center heatmap detection
    pub fn with_thresholds(
        save_interval: usize,
        artifact_dir: PathBuf,
        phase: &str,
        visibility_threshold: f32,
        confidence_threshold: f32,
        center_threshold: f32,
    ) -> Self {
        Self {
            name: Arc::new("image_plot".to_string()),
            save_interval,
            artifact_dir,
            counter: 0,
            current_epoch: 0,
            phase: phase.to_string(),
            visibility_threshold,
            confidence_threshold,
            center_threshold,
            _b: std::marker::PhantomData,
        }
    }

    /// Convert tensor image back to DynamicImage
    fn tensor_to_image(&self, tensor: Tensor<B, 3>) -> DynamicImage {
        // tensor shape: [3, height, width] or [height, width, 3]
        // We need to handle both formats
        let shape = tensor.shape();

        // Permute CHW to HWC so that flattening produces interleaved RGB
        // [3, H, W] -> [H, W, 3]
        let tensor_hwc = if shape.len() == 3 && shape[0] == 3 {
            tensor.permute([1, 2, 0])
        } else {
            tensor.clone()
        };

        let height = tensor_hwc.shape()[0] as u32;
        let width = tensor_hwc.shape()[1] as u32;

        // Denormalize: multiply by 255
        let denormalized = tensor_hwc.mul_scalar(255.0);

        // Clamp to [0, 255]
        let clamped = denormalized.clamp(0.0, 255.0);

        // Convert to u8
        let data = clamped.into_data().to_vec::<f32>().unwrap();
        let bytes: Vec<u8> = data.iter().map(|&x| x.clamp(0.0, 255.0) as u8).collect();

        // Create RGB image
        let img = RgbImage::from_raw(width, height, bytes).expect("Invalid image dimensions");
        DynamicImage::ImageRgb8(img)
    }

    /// Draw keypoints on an image with optional thresholding
    /// If threshold is Some, keypoints are expected to be [x, y, score] and only those
    /// with score >= threshold will be drawn
    fn draw_keypoints(
        &self,
        image: &mut RgbImage,
        keypoints: &[[f32; 3]],
        color: [u8; 3],
        radius: i32,
        threshold: Option<f32>,
    ) {
        draw_keypoints(image, keypoints, color, radius, threshold);
    }

    /// Draw skeleton lines between keypoints with optional thresholding
    /// If threshold is Some, keypoints are expected to be [x, y, score] and only lines
    /// where both endpoints have score >= threshold will be drawn
    fn draw_skeleton(
        &self,
        image: &mut RgbImage,
        keypoints: &[[f32; 3]],
        color: [u8; 3],
        threshold: Option<f32>,
        skeleton: &[(usize, usize)],
    ) {
        draw_skeleton(image, keypoints, color, threshold, skeleton);
    }

    /// Create a visualization image with multiple ground truth subjects and multiple predicted subjects.
    /// Ground truth subjects are drawn as filled circles with solid skeleton lines.
    /// Predicted subjects are drawn as cross marks with dashed skeleton lines.
    fn create_visualization_image_multi(
        &self,
        image_tensor: Tensor<B, 3>,
        gt_subjects: &[Vec<[f32; 3]>],
        predicted_subjects: &[Vec<[f32; 3]>],
        skeleton: &[(usize, usize)],
    ) -> DynamicImage {
        let img = self.tensor_to_image(image_tensor);
        let mut rgb = img.to_rgb8();

        let gt_colors = [
            [0, 255, 0],   // green
            [0, 255, 255], // cyan
            [255, 255, 0], // yellow
            [255, 0, 255], // magenta
        ];

        // Draw each ground truth subject as filled circles + solid skeleton
        for (i, gt) in gt_subjects.iter().enumerate() {
            let color = gt_colors[i % gt_colors.len()];
            self.draw_keypoints(&mut rgb, gt, color, 3, Some(self.visibility_threshold));
            self.draw_skeleton(&mut rgb, gt, color, Some(self.visibility_threshold), skeleton);
        }

        let pred_colors = [
            [255, 0, 0],     // red
            [0, 0, 255],     // blue
            [255, 255, 255], // white
            [255, 165, 0],   // orange
        ];

        // Draw each predicted subject as cross marks + dashed skeleton
        for (i, pred) in predicted_subjects.iter().enumerate() {
            let color = pred_colors[i % pred_colors.len()];
            draw_cross_keypoints(&mut rgb, pred, color, 3, Some(self.confidence_threshold));
            draw_dashed_skeleton(&mut rgb, pred, color, Some(self.confidence_threshold), skeleton, 4);
        }

        DynamicImage::ImageRgb8(rgb)
    }

    /// Create heatmap visualization
    /// Combines all joint heatmaps into a single image using maximum projection.
    /// For each pixel, the maximum value across all joints is used.
    fn create_heatmap_visualization(
        &self,
        heatmaps: &Tensor<B, 4>, // [batch=1, n_joints, height, width]
    ) -> DynamicImage {
        let height = heatmaps.shape()[2];
        let width = heatmaps.shape()[3];

        // Use tensor operations for efficient max projection across joints
        // max_dim(1) computes max across joint dimension, resulting in [1, 1, height, width]
        let max_projection = heatmaps.clone().max_dim(1);
        
        // Squeeze to remove the now-size-1 dimensions: [1, 1, height, width] -> [height, width]
        let max_projection_2d: Tensor<B, 2> = max_projection.squeeze_dims::<2>(&[0, 1]);
        
        // Get global max for normalization
        let global_max = max_projection_2d.clone().max().into_scalar().elem::<f32>();

        // Get the flattened max values for efficient pixel iteration
        let max_values = max_projection_2d.to_data().to_vec::<f32>().unwrap();

        // Create a blank image
        let mut rgb = RgbImage::new(width as u32, height as u32);

        // Fill image using pre-computed max values (single pass, O(height * width))
        for y in 0..height {
            for x in 0..width {
                let pixel_idx = y * width + x;
                let max_val = max_values[pixel_idx];

                // Normalize to [0, 1]
                let normalized = if global_max > 0.0 {
                    (max_val / global_max).clamp(0.0, 1.0)
                } else {
                    0.0
                };

                // Apply heatmap coloring
                let color = self.heatmap_color(normalized);
                rgb.put_pixel(
                    x as u32,
                    y as u32,
                    Rgb([
                        (color[0] * 255.0) as u8,
                        (color[1] * 255.0) as u8,
                        (color[2] * 255.0) as u8,
                    ]),
                );
            }
        }

        DynamicImage::ImageRgb8(rgb)
    }

    /// Convert a value in [0, 1] to heatmap color
    fn heatmap_color(&self, value: f32) -> [f32; 3] {
        let value = value.clamp(0.0, 1.0);
        let r = value;
        let g = if value < 0.5 {
            value * 2.0
        } else {
            (1.0 - value) * 2.0
        };
        let b = 1.0 - value;
        [r, g, b]
    }

    /// Save an image to disk
    fn save_image(&self, image: DynamicImage, filename: &str, subdir: &str) {
        let dir = self.artifact_dir.join(subdir);
        std::fs::create_dir_all(&dir).unwrap();

        let path = dir.join(filename);
        image.save(&path).unwrap();
    }
}

impl<B: Backend> Metric for ImagePlotMetric<B> {
    type Input = ImagePlotInput<B>;

    fn name(&self) -> burn::train::metric::MetricName {
        self.name.clone()
    }

    fn update(&mut self, item: &Self::Input, metadata: &MetricMetadata) -> SerializedEntry {
        self.counter += 1;

        // Get batch information from metadata
        let batch_index = metadata.progress.items_processed;

        // Check if we should save images on this batch
        if self.counter % self.save_interval != 0 {
            // Return an empty serialized entry - this metric doesn't produce numeric values
            SerializedEntry::new(" ".to_string(), " ".to_string())
        } else {
            // Get images and pose_2d from the input
            let images = match &item.images {
                Some(img) => img,
                None => return SerializedEntry::new(" ".to_string(), " ".to_string()),
            };
            let pose_2d = match &item.pose_2d {
                Some(pose) => pose,
                None => return SerializedEntry::new(" ".to_string(), " ".to_string()),
            };

            let batch_size = images.shape()[0];

            // Process each sample in the batch (up to a reasonable limit)
            let num_samples_to_save = batch_size.min(4); // Save max 4 samples per batch

            for sample_idx in 0..num_samples_to_save {
                // Extract single sample tensors
                let image_tensor = images
                    .clone()
                    .slice(s![sample_idx, .., .., ..])
                    .squeeze_dim::<3>(0);

                // Extract ALL subjects' ground truth poses from pose_2d [B, max_subjects, 22, 3]
                let n_subjects = pose_2d.shape()[1];
                let mut all_gt_subjects: Vec<Vec<[f32; 3]>> = Vec::new();
                for s in 0..n_subjects {
                    let pose_2d_sample = pose_2d
                        .clone()
                        .slice(s![sample_idx, s, .., ..])
                        .squeeze_dim::<3>(0);
                    let pose_data = pose_2d_sample.to_data().to_vec::<f32>().unwrap();
                    let gt_keypoints: Vec<[f32; 3]> =
                        pose_data.chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
                    // Only include subjects with at least one visible keypoint
                    if gt_keypoints.iter().any(|kp| kp[2] > 0.0) {
                        all_gt_subjects.push(gt_keypoints);
                    }
                }

                // Get the full model output for this sample [1, n_kp*3, H, W]
                let model_output_sample = item
                    .predictions
                    .clone()
                    .slice(s![sample_idx..sample_idx + 1, .., .., ..]);

                // Derive n_keypoints from model output channels (n_kp + 3 = n_kp keypoint + 1 center + 2 offset)
                let n_keypoints = model_output_sample.shape()[1] - crate::models::heads::keypoint2d_head::extra_channels(0);

                // Read heatmap dimensions
                let heatmap_height = model_output_sample.shape()[2] as f32;
                let heatmap_width = model_output_sample.shape()[3] as f32;

                // Scale from heatmap-space to image-space for visualization
                let img_height = image_tensor.shape()[1] as f32;
                let img_width = image_tensor.shape()[2] as f32;
                let scale_x = img_width / heatmap_width;
                let scale_y = img_height / heatmap_height;

                // Multi-subject inference via center-based detection (DEKR-style)
                let device = model_output_sample.device();
                let all_poses = multi_subject_inference(
                    &model_output_sample,
                    n_keypoints,
                    self.confidence_threshold,
                    self.center_threshold,
                    &device,
                );

                // Convert grouped poses to [x, y, confidence] in image-space
                let predicted_subjects: Vec<Vec<[f32; 3]>> = all_poses
                    .into_iter()
                    .flatten()
                    .map(|pose| {
                        pose.keypoints
                            .iter()
                            .map(|kp| [kp[0] * scale_x, kp[1] * scale_y, kp[2]])
                            .collect()
                    })
                    .collect();

                // Convert image tensor to DynamicImage
                let visualization = self.create_visualization_image_multi(
                    image_tensor,
                    &all_gt_subjects,
                    &predicted_subjects,
                    item.skeleton,
                );

                // Save visualization
                let filename = format!(
                    "epoch_{:04}_batch_{:06}_sample_{}_{}.png",
                    self.current_epoch, batch_index, sample_idx, self.phase
                );
                self.save_image(
                    visualization,
                    &filename,
                    format!("visualizations/{}/{}", self.phase, self.current_epoch).as_str(),
                );

                // Save heatmap visualization for predictions (only keypoint channels)
                let heatmap_pred =
                    self.create_heatmap_visualization(&item.predictions.clone().slice(s![
                        sample_idx..sample_idx + 1,
                        0..n_keypoints,
                        ..,
                        ..
                    ]));
                let heatmap_filename = format!(
                    "epoch_{:04}_batch_{:06}_sample_{}_heatmap_pred_{}.png",
                    self.current_epoch, batch_index, sample_idx, self.phase
                );
                self.save_image(
                    heatmap_pred,
                    &heatmap_filename,
                    format!("heatmaps/{}/{}", self.phase, self.current_epoch).as_str(),
                );

                // Save heatmap visualization for targets
                let heatmap_target =
                    self.create_heatmap_visualization(&item.targets.clone().slice(s![
                        sample_idx..sample_idx + 1,
                        ..,
                        ..,
                        ..
                    ]));
                let heatmap_target_filename = format!(
                    "epoch_{:04}_batch_{:06}_sample_{}_heatmap_target_{}.png",
                    self.current_epoch, batch_index, sample_idx, self.phase
                );
                self.save_image(
                    heatmap_target,
                    &heatmap_target_filename,
                    format!("heatmaps/{}/{}", self.phase, self.current_epoch).as_str(),
                );
            }

            // Return empty serialized entry
            SerializedEntry::new(" ".to_string(), " ".to_string())
        }
    }

    fn clear(&mut self) {
        // Reset counter at the beginning of each epoch
        self.counter = 0;
        self.current_epoch += 1;
    }

    fn attributes(&self) -> MetricAttributes {
        // This is not a numeric metric, so we return None
        MetricAttributes::None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::LibTorch;
    use image::RgbImage;

    type Backend = LibTorch;

    #[test]
    fn test_new() {
        let save_interval = 5;
        let artifact_dir = PathBuf::from("/tmp/test_artifacts");
        let phase = "train";

        let metric = ImagePlotMetric::<Backend>::new(save_interval, artifact_dir, phase);

        assert_eq!(*metric.name, "image_plot");
        assert_eq!(metric.save_interval, 5);
        assert_eq!(metric.phase, "train");
        assert_eq!(metric.counter, 0);
        assert_eq!(metric.current_epoch, 0);
    }

    #[test]
    fn test_heatmap_color() {
        let metric = ImagePlotMetric::<Backend>::new(1, PathBuf::new(), "test");

        // Test at value 0.0 (should be blue)
        let color_0 = metric.heatmap_color(0.0);
        assert_eq!(color_0[0], 0.0, "Red should be 0 at value 0");
        assert_eq!(color_0[1], 0.0, "Green should be 0 at value 0");
        assert_eq!(color_0[2], 1.0, "Blue should be 1 at value 0");

        // Test at value 1.0 (should be red)
        let color_1 = metric.heatmap_color(1.0);
        assert_eq!(color_1[0], 1.0, "Red should be 1 at value 1");
        assert_eq!(color_1[1], 0.0, "Green should be 0 at value 1");
        assert_eq!(color_1[2], 0.0, "Blue should be 0 at value 1");

        // Test at value 0.5 (should have green peak)
        let color_half = metric.heatmap_color(0.5);
        assert_eq!(color_half[0], 0.5, "Red should be 0.5 at value 0.5");
        assert_eq!(color_half[1], 1.0, "Green should be 1 at value 0.5");
        assert_eq!(color_half[2], 0.5, "Blue should be 0.5 at value 0.5");

        // Test clamping
        let color_over = metric.heatmap_color(1.5);
        assert_eq!(color_over[0], 1.0, "Red should be clamped to 1");

        let color_under = metric.heatmap_color(-0.5);
        assert_eq!(
            color_under[2], 1.0,
            "Blue should be clamped, so value=0 gives blue=1"
        );
    }

    #[test]
    fn test_tensor_to_image_chw() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let metric = ImagePlotMetric::<Backend>::new(1, PathBuf::new(), "test");

        // Create a simple CHW tensor (3, 32, 32) with some pattern
        let image_data: Vec<f32> = (0..32 * 32 * 3).map(|i| (i % 256) as f32 / 255.0).collect();
        let tensor =
            Tensor::<Backend, 1>::from_data(image_data.as_slice(), &device).reshape([3, 32, 32]);

        let image = metric.tensor_to_image(tensor);

        // Should be a valid RGB8 image
        match image {
            DynamicImage::ImageRgb8(img) => {
                assert_eq!(img.width(), 32);
                assert_eq!(img.height(), 32);
            }
            _ => panic!("Expected RGB8 image"),
        }
    }

    #[test]
    fn test_tensor_to_image_hwc() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let metric = ImagePlotMetric::<Backend>::new(1, PathBuf::new(), "test");

        // Create a simple HWC tensor (32, 32, 3) with some pattern
        let image_data: Vec<f32> = (0..32 * 32 * 3).map(|i| (i % 256) as f32 / 255.0).collect();
        let tensor =
            Tensor::<Backend, 1>::from_data(image_data.as_slice(), &device).reshape([32, 32, 3]);

        let image = metric.tensor_to_image(tensor);

        // Should be a valid RGB8 image
        match image {
            DynamicImage::ImageRgb8(img) => {
                assert_eq!(img.width(), 32);
                assert_eq!(img.height(), 32);
            }
            _ => panic!("Expected RGB8 image"),
        }
    }

    #[test]
    fn test_draw_keypoints() {
        let metric = ImagePlotMetric::<Backend>::new(1, PathBuf::new(), "test");

        // Create a blank 32x32 image
        let mut image = RgbImage::new(32, 32);

        // Draw some keypoints with scores (no threshold)
        let keypoints = vec![[10.0, 10.0, 1.0], [20.0, 20.0, 1.0]];

        metric.draw_keypoints(&mut image, &keypoints, [255, 0, 0], 2, None);

        // Check that the pixels at the keypoint positions are red
        let pixel_1 = image.get_pixel(10, 10);
        assert_eq!(
            *pixel_1,
            Rgb([255, 0, 0]),
            "Keypoint at (10,10) should be red"
        );

        let pixel_2 = image.get_pixel(20, 20);
        assert_eq!(
            *pixel_2,
            Rgb([255, 0, 0]),
            "Keypoint at (20,20) should be red"
        );
    }

    #[test]
    fn test_draw_skeleton() {
        let metric = ImagePlotMetric::<Backend>::new(1, PathBuf::new(), "test");

        // Create a blank image
        let mut image = RgbImage::new(64, 64);

        // Create keypoints that should form a skeleton
        // Using HORSE10_SKELETON, we need at least 22 keypoints with scores
        let mut keypoints = vec![[0.0, 0.0, 1.0]; 22];
        // Set some visible keypoints that should form connections
        keypoints[0] = [10.0, 10.0, 1.0]; // nose
        keypoints[1] = [15.0, 12.0, 1.0]; // eye

        metric.draw_skeleton(&mut image, &keypoints, [0, 255, 0], None, HORSE10_SKELETON);

        // Since we have the connection (0, 1) in HORSE10_SKELETON, there should be a green line
        // between (10,10) and (15,12)
        // At minimum, the endpoints should be drawn
        // Note: the skeleton drawing skips points with coordinates <= 0, so our test points should be fine
    }

    #[test]
    fn test_draw_line() {
        // Create a blank image
        let mut image = RgbImage::new(64, 64);

        // Draw a line from (5, 5) to (10, 10)
        draw_line(&mut image, [5.0, 5.0], [10.0, 10.0], [255, 0, 0]);

        // Check that the endpoints and some intermediate points are red
        let pixel_start = image.get_pixel(5, 5);
        let pixel_end = image.get_pixel(10, 10);

        assert_eq!(*pixel_start, Rgb([255, 0, 0]), "Start point should be red");
        assert_eq!(*pixel_end, Rgb([255, 0, 0]), "End point should be red");
    }

    #[test]
    fn test_create_visualization_image() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let metric = ImagePlotMetric::<Backend>::new(1, PathBuf::new(), "test");

        // Create a simple normalized image tensor (3, 32, 32) with mid-gray values
        let image_data: Vec<f32> = vec![0.5f32; 32 * 32 * 3];
        let image_tensor =
            Tensor::<Backend, 1>::from_data(image_data.as_slice(), &device).reshape([3, 32, 32]);

        // Ground truth keypoints - all visible
        let mut gt_keypoints = vec![[0.0, 0.0, 0.0f32]; 22];
        for i in 0..22 {
            let x = (i * 2) as f32 + 5.0;
            let y = (i as f32) + 5.0;
            gt_keypoints[i] = [x, y, 1.0]; // visible
        }

        // Predicted keypoints with confidence values (all high confidence)
        let pred_keypoints: Vec<[f32; 3]> = (0..22)
            .map(|i| {
                let x = (i * 2) as f32 + 6.0; // slightly offset from GT
                let y = (i as f32) + 6.0;
                [x, y, 0.9] // high confidence (> 0.75)
            })
            .collect();

        let result = metric.create_visualization_image_multi(
            image_tensor,
            &[gt_keypoints],
            &[pred_keypoints],
            HORSE10_SKELETON,
        );

        // Should be a valid image
        match result {
            DynamicImage::ImageRgb8(img) => {
                assert_eq!(img.width(), 32);
                assert_eq!(img.height(), 32);
            }
            _ => panic!("Expected RGB8 image"),
        }
    }

    #[test]
    fn test_create_heatmap_visualization() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let metric = ImagePlotMetric::<Backend>::new(1, PathBuf::new(), "test");

        // Create a simple heatmap tensor with peaks
        let mut heatmap_data = vec![0.0f32; 22 * 32 * 32]; // 22 joints, 32x32
        // Set peaks at different joints and positions
        // Joint 0 at (10, 10) with value 0.8
        let idx0 = 0 * 32 * 32 + 10 * 32 + 10;
        heatmap_data[idx0] = 0.8;
        // Joint 5 at (15, 15) with value 1.0 (highest)
        let idx5 = 5 * 32 * 32 + 15 * 32 + 15;
        heatmap_data[idx5] = 1.0;
        // Joint 10 at (20, 20) with value 0.5
        let idx10 = 10 * 32 * 32 + 20 * 32 + 20;
        heatmap_data[idx10] = 0.5;

        let heatmap_tensor = Tensor::<Backend, 1>::from_data(heatmap_data.as_slice(), &device)
            .reshape([1, 22, 32, 32]);

        let result = metric.create_heatmap_visualization(&heatmap_tensor);

        // Should be a valid image
        match result {
            DynamicImage::ImageRgb8(img) => {
                assert_eq!(img.width(), 32);
                assert_eq!(img.height(), 32);

                // Check that peak positions have color (all joints should be processed now)
                // Position (15, 15) should have the heatmap color for max value 1.0 (red)
                let pixel_max = img.get_pixel(15, 15);
                assert!(
                    pixel_max[0] > 0 || pixel_max[1] > 0 || pixel_max[2] > 0,
                    "Peak position (15,15) should have some color, got {:?}",
                    pixel_max
                );

                // Position (10, 10) should also have color from joint 0
                let pixel0 = img.get_pixel(10, 10);
                assert!(
                    pixel0[0] > 0 || pixel0[1] > 0 || pixel0[2] > 0,
                    "Peak position (10,10) should have some color, got {:?}",
                    pixel0
                );

                // Position (20, 20) should also have color from joint 10
                let pixel10 = img.get_pixel(20, 20);
                assert!(
                    pixel10[0] > 0 || pixel10[1] > 0 || pixel10[2] > 0,
                    "Peak position (20,20) should have some color, got {:?}",
                    pixel10
                );
            }
            _ => panic!("Expected RGB8 image"),
        }
    }

    #[test]
    fn test_save_image_directory_creation() {
        // Test that the save_image method creates the necessary directories
        // We'll use a temporary directory that we know exists
        use std::fs;

        let device = burn::backend::libtorch::LibTorchDevice::Cpu;

        // Create a temporary directory in target (which should exist)
        let temp_base = PathBuf::from("target");
        let artifact_dir = temp_base.join("test_artifacts");

        // Clean up any previous test artifacts
        let _ = fs::remove_dir_all(&artifact_dir);

        let metric = ImagePlotMetric::<Backend>::new(1, artifact_dir.clone(), "test");

        // Create a simple test image
        let image_data: Vec<f32> = vec![0.5f32; 32 * 32 * 3];
        let image_tensor =
            Tensor::<Backend, 1>::from_data(image_data.as_slice(), &device).reshape([3, 32, 32]);

        let test_image = metric.tensor_to_image(image_tensor);

        // Save the image
        let filename = "test_image.png";
        let subdir = "test_subdir";
        metric.save_image(test_image, filename, subdir);

        // Check that the file was created
        let expected_path = artifact_dir.join(subdir).join(filename);
        assert!(
            expected_path.exists(),
            "Image file should be saved at {:?}",
            expected_path
        );

        // Clean up
        let _ = fs::remove_dir_all(&artifact_dir);
    }

    #[test]
    fn test_metric_update_no_save() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let artifact_dir = PathBuf::from("target");

        let mut metric = ImagePlotMetric::<Backend>::new(5, artifact_dir, "test");

        // Create test input with proper 4D tensors
        let predictions = Tensor::<Backend, 4>::zeros([2, 25, 32, 32], &device);
        let targets = Tensor::<Backend, 4>::zeros([2, 22, 32, 32], &device);
        let images = Tensor::<Backend, 4>::zeros([2, 3, 32, 32], &device);
        let pose_2d = Tensor::<Backend, 4>::zeros([2, 1, 22, 3], &device);

        let input = ImagePlotInput {
            predictions,
            targets,
            images: Some(images),
            pose_2d: Some(pose_2d),
            skeleton: HORSE10_SKELETON,
        };

        // Create test metadata manually
        let metadata = burn::train::metric::MetricMetadata {
            progress: burn::data::dataloader::Progress {
                items_processed: 1,
                items_total: 100,
            },
            global_progress: burn::data::dataloader::Progress {
                items_processed: 0,
                items_total: 100,
            },
            iteration: Some(0),
            lr: None,
        };

        // First update - should not save (counter=1, save_interval=5)
        let result = metric.update(&input, &metadata);

        // Counter should be incremented
        assert_eq!(metric.counter, 1);

        // Result should be empty (no numeric value) - check the formatted and serialized fields
        assert_eq!(result.formatted, " ");
        assert_eq!(result.serialized, " ");
    }

    #[test]
    fn test_metric_clear() {
        let artifact_dir = PathBuf::from("target");

        let mut metric = ImagePlotMetric::<Backend>::new(1, artifact_dir, "test");

        // Simulate some progress
        metric.counter = 10;
        metric.current_epoch = 5;

        // Clear should reset counter and increment epoch
        metric.clear();

        assert_eq!(metric.counter, 0, "Counter should be reset to 0");
        assert_eq!(metric.current_epoch, 6, "Epoch should be incremented");
    }

    #[test]
    fn test_metric_attributes() {
        let artifact_dir = PathBuf::from("target");

        let metric = ImagePlotMetric::<Backend>::new(1, artifact_dir, "test");

        let attrs = metric.attributes();

        // Should be None since this is not a numeric metric
        match attrs {
            MetricAttributes::None => {}
            _ => panic!("Expected MetricAttributes::None"),
        }
    }

    #[test]
    fn test_metric_name() {
        let artifact_dir = PathBuf::from("target");

        let metric = ImagePlotMetric::<Backend>::new(1, artifact_dir, "test");

        let name = metric.name();
        assert_eq!(*name, "image_plot");
    }
}
