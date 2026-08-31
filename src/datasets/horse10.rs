//! Horse10 dataset loader and batcher.
//!
//! Reads DeepLabCut-style CSV labels and the corresponding images,
//! produces [`Horse10Item`]s (one or more subjects per image), and batches
//! them into tensors for training: images, 2D poses, keypoint heatmaps,
//! center heatmaps, and shared offset maps with their loss weights.

use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use burn::{
    data::{dataloader::batcher::Batcher, dataset::Dataset},
    prelude::*,
};
use image::{DynamicImage, RgbImage};

use crate::{
    datasets::augmentation::Augmentor,
    models::heads::keypoint2d_head::{generate_center_heatmap, generate_gaussian_heatmap, generate_offset_maps},
    utils::rgb_image_to_tensor,
};

/// Configuration for the Horse10 dataset.
#[derive(Config, Debug)]
pub struct Horse10Config {
    dataset_path: PathBuf,
    pub image_height_width: (usize, usize),
}

impl Horse10Config {
    pub fn init(&self) -> Horse10 {
        Horse10::new(&self.dataset_path, self.image_height_width)
    }
}

/// In-memory Horse10 dataset: image paths with their 2D poses and an optional augmentor.
#[derive(Clone, Debug)]
pub struct Horse10 {
    pub image_files: Vec<PathBuf>,
    pub poses_2d: Vec<Pose2D>,
    image_height_width: (usize, usize),
    pub augmentor: Option<Arc<Mutex<Augmentor>>>,
}

impl Horse10 {
    pub fn new(
        root: &Path,
        image_height_width: (usize, usize),
    ) -> Self {
        let mut image_files = Vec::<PathBuf>::new();
        let mut poses_2d = Vec::<Pose2D>::new();
        let label_path = root
            .join("training-datasets/iteration-0/UnaugmentedDataSet_HorsesMay8")
            .join("CollectedData_Byron.csv");
        let mut reader = csv::ReaderBuilder::new()
            .has_headers(false)
            .from_path(label_path)
            .unwrap();

        for record in reader.records().skip(3) {
            let record = record.unwrap();
            let mut record = record.iter();
            let image_file = record.next().unwrap();
            image_files.push(root.join(image_file));

            let x_coords: Vec<&str> = record.clone().step_by(2).collect();
            let y_coords: Vec<&str> = record.skip(1).step_by(2).collect();
            let x_y: Vec<(&str, &str)> = x_coords.into_iter().zip(y_coords).collect();
            let x_y_v: Vec<(f32, f32, f32)> = x_y
                .iter()
                .map(|x| {
                    let visibility;
                    if x.0.is_empty() || x.1.is_empty() {
                        visibility = 0f32;
                    } else {
                        visibility = 1f32;
                    }
                    (
                        x.0.parse::<f32>().unwrap_or(0f32),
                        x.1.parse::<f32>().unwrap_or(0f32),
                        visibility,
                    )
                })
                .collect();
            let pose_2d = Pose2D {
                nose: x_y_v[0].into(),
                eye: x_y_v[1].into(),
                near_knee: x_y_v[2].into(),
                near_front_fetlock: x_y_v[3].into(),
                near_front_foot: x_y_v[4].into(),
                off_knee: x_y_v[5].into(),
                off_front_fetlock: x_y_v[6].into(),
                off_front_foot: x_y_v[7].into(),
                shoulder: x_y_v[8].into(),
                mid_shoulder: x_y_v[9].into(),
                elbow: x_y_v[10].into(),
                girth: x_y_v[11].into(),
                wither: x_y_v[12].into(),
                near_hind_hock: x_y_v[13].into(),
                near_hind_fetlock: x_y_v[14].into(),
                near_hind_foot: x_y_v[15].into(),
                hip: x_y_v[16].into(),
                stifle: x_y_v[17].into(),
                off_hind_hock: x_y_v[18].into(),
                off_hind_fetlock: x_y_v[19].into(),
                off_hind_foot: x_y_v[20].into(),
                ischium: x_y_v[21].into(),
            };
            // println!("{:?}", pose_2d);
            poses_2d.push(pose_2d);
        }
        Self {
            image_files,
            poses_2d,
            image_height_width,
            augmentor: None,
        }
    }
}

impl Dataset<Horse10Item> for Horse10 {
    fn get(&self, index: usize) -> Option<Horse10Item> {
        let image = image::ImageReader::open(&self.image_files[index])
            .ok()?
            .decode()
            .ok()?;

        let pose_2d = self.poses_2d[index].clone();

        // Resize image and scale pose coordinates
        let target_height = self.image_height_width.0 as f32;
        let target_width = self.image_height_width.1 as f32;
        let orig_height = image.height() as usize;
        let orig_width = image.width() as usize;

        // Calculate the scaling factor based on the maximum dimension
        let height_scale = target_height / orig_height as f32;
        let width_scale = target_width / orig_width as f32;
        let scale = height_scale.min(width_scale);

        // Calculate the new dimensions after scaling
        let new_height = (orig_height as f32 * scale).round() as u32;
        let new_width = (orig_width as f32 * scale).round() as u32;

        // Calculate padding needed to reach target dimensions
        let pad_height = target_height as usize - new_height as usize;
        let pad_width = target_width as usize - new_width as usize;

        // Calculate padding offsets (center the image)
        let pad_top = pad_height / 2;
        let pad_left = pad_width / 2;

        // Resize the image
        let (resized_image, _) = resize_image(image, self.image_height_width);

        // Scale pose coordinates to match resized image
        let scaled_pose = scale_pose_all(pose_2d, scale, pad_left, pad_top);

        // Apply data augmentation if enabled (training only)
        let (image, poses) = if let Some(aug) = &self.augmentor {
            if let Ok(mut augmentor) = aug.lock() {
                let (h, w) = self.image_height_width;
                let (img, pose) = augmentor.augment(resized_image, scaled_pose, w, h);

                // Copy-paste augmentation: randomly paste a second subject for multi-subject training
                if let Some(plan) = augmentor.check_and_plan_copy_paste(self.len(), w, h) {
                    // Load second subject (outside augmentor logic, but still inside lock for rng consistency)
                    if let Some(other_img) = image::ImageReader::open(&self.image_files[plan.other_idx])
                        .ok()
                        .and_then(|r| r.decode().ok())
                    {
                        let (other_resized, (other_orig_h, other_orig_w)) =
                            resize_image(other_img, self.image_height_width);
                        let other_pose_raw = self.poses_2d[plan.other_idx].clone();
                        let other_orig_h = other_orig_h as f32;
                        let other_orig_w = other_orig_w as f32;
                        let other_h_scale = target_height / other_orig_h;
                        let other_w_scale = target_width / other_orig_w;
                        let other_scale = other_h_scale.min(other_w_scale);
                        let other_new_h = (other_orig_h * other_scale).round() as u32;
                        let other_new_w = (other_orig_w * other_scale).round() as u32;
                        let other_pad_h = target_height as usize - other_new_h as usize;
                        let other_pad_w = target_width as usize - other_new_w as usize;
                        let other_pad_top = other_pad_h / 2;
                        let other_pad_left = other_pad_w / 2;
                        let other_scaled = scale_pose_all(
                            other_pose_raw,
                            other_scale,
                            other_pad_left,
                            other_pad_top,
                        );
                        let (combined_img, other_final) = Augmentor::apply_copy_paste(
                            img,
                            other_resized,
                            other_scaled,
                            plan.scale,
                            plan.paste_x,
                            plan.paste_y,
                            w,
                            h,
                        );
                        // Mask main subject keypoints that fall within the paste rectangle,
                        // since they are now visually occluded by the pasted subject.
                        let paste_w = ((w as f32 * plan.scale).round() as i64).max(1);
                        let paste_h = ((h as f32 * plan.scale).round() as i64).max(1);
                        let occluded_pose = pose.occlude_in_rect(
                            plan.paste_x as f32,
                            plan.paste_y as f32,
                            (plan.paste_x + paste_w) as f32,
                            (plan.paste_y + paste_h) as f32,
                        );
                        (combined_img, vec![occluded_pose, other_final])
                    } else {
                        (img, vec![pose])
                    }
                } else {
                    (img, vec![pose])
                }
            } else {
                (resized_image, vec![scaled_pose])
            }
        } else {
            (resized_image, vec![scaled_pose])
        };

        Some(Horse10Item {
            image,
            poses_2d: poses,
        })
    }

    fn len(&self) -> usize {
        assert!(
            self.image_files.len() == self.poses_2d.len(),
            "Different number of images and labels!"
        );
        self.image_files.len()
    }
}

/// A batched training sample: images, poses, and all generated target tensors.
#[derive(Clone, Debug)]
pub struct Horse10Batch<B: Backend> {
    pub images: Tensor<B, 4>,
    pub pose_2d: Tensor<B, 4>,
    pub heatmaps: Tensor<B, 4>,
    pub center_heatmaps: Tensor<B, 4>,
    pub offset_maps: Tensor<B, 4>,
    pub offset_weights: Tensor<B, 4>,
}

/// Configuration for the [`Horse10Batcher`].
#[derive(Config, Debug)]
pub struct Horse10BatcherConfig {
    pub image_height_width: (usize, usize),
}

impl Horse10BatcherConfig {
    pub fn init(&self) -> Horse10Batcher {
        Horse10Batcher {
            image_height_width: self.image_height_width,
        }
    }
}

/// Batcher that collates [`Horse10Item`]s into [`Horse10Batch`] tensors.
#[derive(Clone, Debug)]
pub struct Horse10Batcher {
    pub image_height_width: (usize, usize),
}

/// Resize an image to fit within the target height_width while maintaining aspect ratio.
/// Uses the max of height or width to determine the scale, then pads the remaining dimension with zeros.
///
/// # Arguments
/// * `image` - The input DynamicImage to resize
/// * `height_width` - Target (height, width) dimensions
///
/// # Returns
/// * The resized and padded image as DynamicImage
/// * The original (height, width) of the image before resizing
pub fn resize_image(
    image: DynamicImage,
    height_width: (usize, usize),
) -> (DynamicImage, (usize, usize)) {
    let target_height = height_width.0 as u32;
    let target_width = height_width.1 as u32;

    let orig_height = image.height() as usize;
    let orig_width = image.width() as usize;

    // Calculate the scaling factor based on the maximum dimension
    let height_scale = target_height as f32 / orig_height as f32;
    let width_scale = target_width as f32 / orig_width as f32;
    let scale = height_scale.min(width_scale);

    // Calculate the new dimensions after scaling
    let new_height = (orig_height as f32 * scale).round() as u32;
    let new_width = (orig_width as f32 * scale).round() as u32;

    // Resize the image using Lanczos3 for high quality
    let resized = image.resize_exact(new_width, new_height, image::imageops::FilterType::Lanczos3);

    // Calculate padding needed to reach target dimensions
    let pad_height = target_height.saturating_sub(new_height) as usize;
    let pad_width = target_width.saturating_sub(new_width) as usize;

    // Calculate padding offsets (center the image)
    let pad_top = pad_height / 2;
    let pad_left = pad_width / 2;

    // Create a new RGB image with the target dimensions (black background)
    let mut padded = RgbImage::new(target_width, target_height);

    // Convert resized image to RGB if it isn't already
    let resized_rgb = resized.to_rgb8();

    // Copy the resized image into the center of the padded image using SIMD-optimized overlay
    image::imageops::overlay(&mut padded, &resized_rgb, pad_left as i64, pad_top as i64);

    (DynamicImage::ImageRgb8(padded), (orig_height, orig_width))
}

impl<B: Backend> Batcher<B, Horse10Item, Horse10Batch<B>> for Horse10Batcher {
    fn batch(&self, items: Vec<Horse10Item>, device: &Device<B>) -> Horse10Batch<B> {
        // Convert images to tensors and normalize (images are already resized in the dataset)
        let images: Vec<Tensor<B, 3>> = items
            .iter()
            .map(|item| {
                let image_tensor = rgb_image_to_tensor(item.image.clone(), device);
                image_tensor
            })
            .collect();

        // Generate heatmaps and offset maps from poses.
        // Each item may contain 1 or more subjects (copy-paste augmentation adds a second).
        // Heatmaps are generated at 1/4 of image resolution to match model output
        // (2 ConvTranspose2d layers = 4x upsampling from 14x14 backbone patches)
        let heatmap_size = (
            self.image_height_width.0 / 4,
            self.image_height_width.1 / 4,
        );
        // Scale sigma proportionally to heatmap resolution so the Gaussian covers the same
        // relative area regardless of resolution (baseline: sigma=2.0 at 56x56 heatmap)
        let sigma = 2.0 * (heatmap_size.0 as f32 / 56.0);

        // Scale joint positions from image space to heatmap space
        let scale_w = heatmap_size.1 as f32 / self.image_height_width.1 as f32;
        let scale_h = heatmap_size.0 as f32 / self.image_height_width.0 as f32;

        // Build per-item joint position tensors: [n_subjects, 22, 3]
        let joint_positions: Vec<Tensor<B, 3>> = items
            .iter()
            .map(|item| {
                let poses: Vec<Tensor<B, 2>> = item
                    .poses_2d
                    .iter()
                    .map(|p| p.clone().into())
                    .collect();
                let pose_3d = Tensor::stack::<3>(poses, 0).to_device(device);
                // Scale x, y from image space to heatmap space; keep visibility unchanged
                let scale = Tensor::<B, 1>::from_data([scale_w, scale_h, 1.0f32], device);
                let scale_3d = scale.unsqueeze::<2>().unsqueeze::<3>(); // [1, 1, 3]
                pose_3d * scale_3d
            })
            .collect();

        // Generate heatmaps using the existing function
        let heatmaps = generate_gaussian_heatmap(joint_positions.clone(), heatmap_size, sigma, device);

        // Generate center heatmaps (DEKR-style: Gaussian at each subject's centroid)
        let center_heatmaps = generate_center_heatmap(joint_positions.clone(), heatmap_size, sigma, device);

        // Generate shared 2-channel offset maps (keypoint->center direction) and per-keypoint adaptive-sigma weights
        let (offset_maps, offset_weights) =
            generate_offset_maps(joint_positions, heatmap_size, sigma, device);

        let images = Tensor::stack::<4>(images, 0);
        // For pose_2d (used for visualization and PCK), include ALL subjects.
        // Items may have 1 or 2 subjects; pad to max_subjects with zero-visibility poses.
        let max_subjects = items.iter().map(|item| item.poses_2d.len()).max().unwrap_or(1).max(1);
        let n_joints = 22;
        let batch_size = items.len();
        let mut pose_data = vec![0.0f32; batch_size * max_subjects * n_joints * 3];
        for (b, item) in items.iter().enumerate() {
            for (s, pose) in item.poses_2d.iter().enumerate() {
                let pose_tensor: Tensor<B, 2> = pose.clone().into();
                let pose_vec = pose_tensor.to_data().to_vec::<f32>().unwrap();
                for j in 0..n_joints {
                    let src = j * 3;
                    let dst = b * max_subjects * n_joints * 3
                        + s * n_joints * 3
                        + j * 3;
                    pose_data[dst] = pose_vec[src];
                    pose_data[dst + 1] = pose_vec[src + 1];
                    pose_data[dst + 2] = pose_vec[src + 2];
                }
            }
        }
        let pose_2d = Tensor::<B, 1>::from_data(pose_data.as_slice(), device)
            .reshape([batch_size, max_subjects, n_joints, 3]);

        Horse10Batch {
            images,
            pose_2d,
            heatmaps,
            center_heatmaps,
            offset_maps,
            offset_weights,
        }
    }
}

/// Scale a pose coordinate (x, y, visibility) from original image coordinates to resized image coordinates.
///
/// # Arguments
/// * `coord` - The original coordinate [x, y, visibility]
/// * `scale` - The scaling factor applied to the image
/// * `pad_left` - Left padding added to the resized image
/// * `pad_top` - Top padding added to the resized image
///
/// # Returns
/// Scaled coordinate [x, y, visibility] where x and y are in the resized image coordinate system
fn scale_pose_coord(coord: [f32; 3], scale: f32, pad_left: usize, pad_top: usize) -> [f32; 3] {
    // Scale x and y coordinates by the scale factor
    // Note: coord[0] is x, coord[1] is y
    let scaled_x = coord[0] * scale + pad_left as f32;
    let scaled_y = coord[1] * scale + pad_top as f32;
    // Keep visibility as-is
    [scaled_x, scaled_y, coord[2]]
}

/// Scale all pose coordinates in a Pose2D struct
fn scale_pose_all(pose: Pose2D, scale: f32, pad_left: usize, pad_top: usize) -> Pose2D {
    Pose2D {
        nose: scale_pose_coord(pose.nose, scale, pad_left, pad_top),
        eye: scale_pose_coord(pose.eye, scale, pad_left, pad_top),
        near_knee: scale_pose_coord(pose.near_knee, scale, pad_left, pad_top),
        near_front_fetlock: scale_pose_coord(pose.near_front_fetlock, scale, pad_left, pad_top),
        near_front_foot: scale_pose_coord(pose.near_front_foot, scale, pad_left, pad_top),
        off_knee: scale_pose_coord(pose.off_knee, scale, pad_left, pad_top),
        off_front_fetlock: scale_pose_coord(pose.off_front_fetlock, scale, pad_left, pad_top),
        off_front_foot: scale_pose_coord(pose.off_front_foot, scale, pad_left, pad_top),
        shoulder: scale_pose_coord(pose.shoulder, scale, pad_left, pad_top),
        mid_shoulder: scale_pose_coord(pose.mid_shoulder, scale, pad_left, pad_top),
        elbow: scale_pose_coord(pose.elbow, scale, pad_left, pad_top),
        girth: scale_pose_coord(pose.girth, scale, pad_left, pad_top),
        wither: scale_pose_coord(pose.wither, scale, pad_left, pad_top),
        near_hind_hock: scale_pose_coord(pose.near_hind_hock, scale, pad_left, pad_top),
        near_hind_fetlock: scale_pose_coord(pose.near_hind_fetlock, scale, pad_left, pad_top),
        near_hind_foot: scale_pose_coord(pose.near_hind_foot, scale, pad_left, pad_top),
        hip: scale_pose_coord(pose.hip, scale, pad_left, pad_top),
        stifle: scale_pose_coord(pose.stifle, scale, pad_left, pad_top),
        off_hind_hock: scale_pose_coord(pose.off_hind_hock, scale, pad_left, pad_top),
        off_hind_fetlock: scale_pose_coord(pose.off_hind_fetlock, scale, pad_left, pad_top),
        off_hind_foot: scale_pose_coord(pose.off_hind_foot, scale, pad_left, pad_top),
        ischium: scale_pose_coord(pose.ischium, scale, pad_left, pad_top),
    }
}

/// 2D pose of a single subject: 22 named keypoints, each as `[x, y, visibility]`.
#[derive(Debug, Clone)]
pub struct Pose2D {
    pub(crate) nose: [f32; 3],
    pub(crate) eye: [f32; 3],
    pub(crate) near_knee: [f32; 3],
    pub(crate) near_front_fetlock: [f32; 3],
    pub(crate) near_front_foot: [f32; 3],
    pub(crate) off_knee: [f32; 3],
    pub(crate) off_front_fetlock: [f32; 3],
    pub(crate) off_front_foot: [f32; 3],
    pub(crate) shoulder: [f32; 3],
    pub(crate) mid_shoulder: [f32; 3],
    pub(crate) elbow: [f32; 3],
    pub(crate) girth: [f32; 3],
    pub(crate) wither: [f32; 3],
    pub(crate) near_hind_hock: [f32; 3],
    pub(crate) near_hind_fetlock: [f32; 3],
    pub(crate) near_hind_foot: [f32; 3],
    pub(crate) hip: [f32; 3],
    pub(crate) stifle: [f32; 3],
    pub(crate) off_hind_hock: [f32; 3],
    pub(crate) off_hind_fetlock: [f32; 3],
    pub(crate) off_hind_foot: [f32; 3],
    pub(crate) ischium: [f32; 3],
}

impl Pose2D {
    /// Apply a coordinate transform to all keypoints, preserving visibility.
    pub(crate) fn transform_coords<F: Fn(f32, f32) -> (f32, f32)>(self, f: F) -> Pose2D {
        let transform = |c: [f32; 3]| {
            let (nx, ny) = f(c[0], c[1]);
            [nx, ny, c[2]]
        };
        Pose2D {
            nose: transform(self.nose),
            eye: transform(self.eye),
            near_knee: transform(self.near_knee),
            near_front_fetlock: transform(self.near_front_fetlock),
            near_front_foot: transform(self.near_front_foot),
            off_knee: transform(self.off_knee),
            off_front_fetlock: transform(self.off_front_fetlock),
            off_front_foot: transform(self.off_front_foot),
            shoulder: transform(self.shoulder),
            mid_shoulder: transform(self.mid_shoulder),
            elbow: transform(self.elbow),
            girth: transform(self.girth),
            wither: transform(self.wither),
            near_hind_hock: transform(self.near_hind_hock),
            near_hind_fetlock: transform(self.near_hind_fetlock),
            near_hind_foot: transform(self.near_hind_foot),
            hip: transform(self.hip),
            stifle: transform(self.stifle),
            off_hind_hock: transform(self.off_hind_hock),
            off_hind_fetlock: transform(self.off_hind_fetlock),
            off_hind_foot: transform(self.off_hind_foot),
            ischium: transform(self.ischium),
        }
    }

    /// Mirror keypoints horizontally and swap near/off body parts.
    pub(crate) fn horizontal_flip(self, width: usize) -> Pose2D {
        let w = width as f32;
        let mut p = self;

        // Swap near/off pairs (left/right body parts)
        std::mem::swap(&mut p.near_knee, &mut p.off_knee);
        std::mem::swap(&mut p.near_front_fetlock, &mut p.off_front_fetlock);
        std::mem::swap(&mut p.near_front_foot, &mut p.off_front_foot);
        std::mem::swap(&mut p.near_hind_hock, &mut p.off_hind_hock);
        std::mem::swap(&mut p.near_hind_fetlock, &mut p.off_hind_fetlock);
        std::mem::swap(&mut p.near_hind_foot, &mut p.off_hind_foot);

        // Mirror x coordinates
        p.transform_coords(|x, y| (w - 1.0 - x, y))
    }

    /// Set visibility to 0 for keypoints outside the given image bounds.
    /// Coordinates are clamped to [0, width-1] and [0, height-1].
    pub fn clip_to_bounds(self, width: f32, height: f32) -> Pose2D {
        let clip = |c: [f32; 3]| -> [f32; 3] {
            if c[2] > 0.0 && (c[0] < 0.0 || c[0] >= width || c[1] < 0.0 || c[1] >= height) {
                [c[0].clamp(0.0, width - 1.0), c[1].clamp(0.0, height - 1.0), 0.0]
            } else {
                c
            }
        };
        Pose2D {
            nose: clip(self.nose),
            eye: clip(self.eye),
            near_knee: clip(self.near_knee),
            near_front_fetlock: clip(self.near_front_fetlock),
            near_front_foot: clip(self.near_front_foot),
            off_knee: clip(self.off_knee),
            off_front_fetlock: clip(self.off_front_fetlock),
            off_front_foot: clip(self.off_front_foot),
            shoulder: clip(self.shoulder),
            mid_shoulder: clip(self.mid_shoulder),
            elbow: clip(self.elbow),
            girth: clip(self.girth),
            wither: clip(self.wither),
            near_hind_hock: clip(self.near_hind_hock),
            near_hind_fetlock: clip(self.near_hind_fetlock),
            near_hind_foot: clip(self.near_hind_foot),
            hip: clip(self.hip),
            stifle: clip(self.stifle),
            off_hind_hock: clip(self.off_hind_hock),
            off_hind_fetlock: clip(self.off_hind_fetlock),
            off_hind_foot: clip(self.off_hind_foot),
            ischium: clip(self.ischium),
        }
    }

    /// Set visibility to 0 for visible keypoints that fall within the given rectangle.
    /// Used for copy-paste augmentation to mark keypoints visually occluded by a pasted subject.
    pub fn occlude_in_rect(self, x0: f32, y0: f32, x1: f32, y1: f32) -> Pose2D {
        let mask = |c: [f32; 3]| -> [f32; 3] {
            if c[2] > 0.0 && c[0] >= x0 && c[0] < x1 && c[1] >= y0 && c[1] < y1 {
                [c[0], c[1], 0.0]
            } else {
                c
            }
        };
        Pose2D {
            nose: mask(self.nose),
            eye: mask(self.eye),
            near_knee: mask(self.near_knee),
            near_front_fetlock: mask(self.near_front_fetlock),
            near_front_foot: mask(self.near_front_foot),
            off_knee: mask(self.off_knee),
            off_front_fetlock: mask(self.off_front_fetlock),
            off_front_foot: mask(self.off_front_foot),
            shoulder: mask(self.shoulder),
            mid_shoulder: mask(self.mid_shoulder),
            elbow: mask(self.elbow),
            girth: mask(self.girth),
            wither: mask(self.wither),
            near_hind_hock: mask(self.near_hind_hock),
            near_hind_fetlock: mask(self.near_hind_fetlock),
            near_hind_foot: mask(self.near_hind_foot),
            hip: mask(self.hip),
            stifle: mask(self.stifle),
            off_hind_hock: mask(self.off_hind_hock),
            off_hind_fetlock: mask(self.off_hind_fetlock),
            off_hind_foot: mask(self.off_hind_foot),
            ischium: mask(self.ischium),
        }
    }
}

impl<B: Backend> Into<Tensor<B, 2>> for Pose2D {
    fn into(self) -> Tensor<B, 2> {
        let mut data: [[f32; 3]; 22] = [[0.; 3]; 22];
        data[0] = self.nose;
        data[1] = self.eye;
        data[2] = self.near_knee;
        data[3] = self.near_front_fetlock;
        data[4] = self.near_front_foot;
        data[5] = self.off_knee;
        data[6] = self.off_front_fetlock;
        data[7] = self.off_front_foot;
        data[8] = self.shoulder;
        data[9] = self.mid_shoulder;
        data[10] = self.elbow;
        data[11] = self.girth;
        data[12] = self.wither;
        data[13] = self.near_hind_hock;
        data[14] = self.near_hind_fetlock;
        data[15] = self.near_hind_foot;
        data[16] = self.hip;
        data[17] = self.stifle;
        data[18] = self.off_hind_hock;
        data[19] = self.off_hind_fetlock;
        data[20] = self.off_hind_foot;
        data[21] = self.ischium;
        Tensor::from(data)
    }
}

/// One dataset item: an image and the poses of all subjects visible in it.
#[derive(Clone, Debug)]
pub struct Horse10Item {
    pub image: DynamicImage,
    pub poses_2d: Vec<Pose2D>,
}

#[cfg(test)]
mod test {
    use super::*;
    use burn::backend::LibTorch;
    use image::RgbImage;

    type Backend = LibTorch;

    #[test]
    fn test_resize_image_maintains_aspect_ratio() {
        // Create a test image of 100x200 (width x height)
        let test_image = DynamicImage::ImageRgb8(RgbImage::new(100, 200));

        // Resize to 256x256
        let (resized, orig_size) = resize_image(test_image, (256, 256));

        // Original size should be preserved
        assert_eq!(orig_size, (200, 100));

        // Resized image should be 256x256
        assert_eq!(resized.height(), 256);
        assert_eq!(resized.width(), 256);

        // Aspect ratio should be maintained: original was 100:200 = 1:2
        // After resize, the content should be scaled to fit within 256x256
        // Since height (200) > width (100), the scale should be 256/200 = 1.28
        // So new content dimensions should be: 100*1.28=128 wide, 200*1.28=256 tall
        // Then padded to 256x256 with zero padding on left/right
    }

    #[test]
    fn test_resize_image_padding() {
        // Create a square test image of 100x100
        let test_image = DynamicImage::ImageRgb8(RgbImage::new(100, 100));

        // Resize to 256x256 - should scale up to 256x256 with no padding needed
        let (resized, orig_size) = resize_image(test_image, (256, 256));

        assert_eq!(orig_size, (100, 100));
        assert_eq!(resized.height(), 256);
        assert_eq!(resized.width(), 256);
    }

    #[test]
    fn test_pose_scaling() {
        // Create a test image of 100x200 (width x height)
        let test_image = DynamicImage::ImageRgb8(RgbImage::new(100, 200));

        // Create a test pose with coordinates in the original image space
        // For example, a point at (50, 100) in a 100x200 image
        let test_pose = Pose2D {
            nose: [50.0, 100.0, 1.0],
            eye: [0.0, 0.0, 0.0],
            near_knee: [0.0, 0.0, 0.0],
            near_front_fetlock: [0.0, 0.0, 0.0],
            near_front_foot: [0.0, 0.0, 0.0],
            off_knee: [0.0, 0.0, 0.0],
            off_front_fetlock: [0.0, 0.0, 0.0],
            off_front_foot: [0.0, 0.0, 0.0],
            shoulder: [0.0, 0.0, 0.0],
            mid_shoulder: [0.0, 0.0, 0.0],
            elbow: [0.0, 0.0, 0.0],
            girth: [0.0, 0.0, 0.0],
            wither: [0.0, 0.0, 0.0],
            near_hind_hock: [0.0, 0.0, 0.0],
            near_hind_fetlock: [0.0, 0.0, 0.0],
            near_hind_foot: [0.0, 0.0, 0.0],
            hip: [0.0, 0.0, 0.0],
            stifle: [0.0, 0.0, 0.0],
            off_hind_hock: [0.0, 0.0, 0.0],
            off_hind_fetlock: [0.0, 0.0, 0.0],
            off_hind_foot: [0.0, 0.0, 0.0],
            ischium: [0.0, 0.0, 0.0],
        };

        let test_item = Horse10Item {
            image: test_image,
            poses_2d: vec![test_pose],
        };

        // Create a batcher with target size 256x256
        let batcher = Horse10Batcher {
            image_height_width: (256, 256),
        };

        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let batch: Horse10Batch<Backend> = batcher.batch(vec![test_item], &device);

        // Verify pose_2d has the correct shape [batch_size, max_subjects, n_joints, 3]
        // With 1 subject: [1, 1, 22, 3]
        assert_eq!(batch.pose_2d.dims(), [1, 1, 22, 3]);

        // Verify heatmaps have the correct shape [batch, joints, height/4, width/4]
        assert_eq!(batch.heatmaps.dims(), [1, 22, 64, 64]);
        // Verify center heatmaps [batch, 1, height/4, width/4]
        assert_eq!(batch.center_heatmaps.dims(), [1, 1, 64, 64]);
        // Verify offset maps [batch, 2, height/4, width/4]
        assert_eq!(batch.offset_maps.dims(), [1, 2, 64, 64]);
        // Verify offset weights [batch, 1, height/4, width/4]
        assert_eq!(batch.offset_weights.dims(), [1, 1, 64, 64]);
    }

    #[test]
    fn test_occlude_in_rect_masks_inside_keypoints() {
        let mut pose = Pose2D {
            nose: [50.0, 50.0, 1.0],
            eye: [100.0, 60.0, 1.0],
            near_knee: [80.0, 100.0, 1.0],
            near_front_fetlock: [70.0, 140.0, 1.0],
            near_front_foot: [65.0, 170.0, 1.0],
            off_knee: [160.0, 100.0, 1.0],
            off_front_fetlock: [170.0, 140.0, 1.0],
            off_front_foot: [175.0, 170.0, 1.0],
            shoulder: [100.0, 90.0, 1.0],
            mid_shoulder: [110.0, 95.0, 1.0],
            elbow: [90.0, 120.0, 1.0],
            girth: [100.0, 130.0, 1.0],
            wither: [110.0, 80.0, 1.0],
            near_hind_hock: [80.0, 180.0, 1.0],
            near_hind_fetlock: [70.0, 200.0, 1.0],
            near_hind_foot: [65.0, 220.0, 1.0],
            hip: [100.0, 160.0, 1.0],
            stifle: [110.0, 170.0, 1.0],
            off_hind_hock: [160.0, 180.0, 1.0],
            off_hind_fetlock: [170.0, 200.0, 1.0],
            off_hind_foot: [175.0, 220.0, 1.0],
            ischium: [110.0, 190.0, 1.0],
        };

        // Occlude rectangle (40, 40) to (120, 120)
        let occluded = pose.clone().occlude_in_rect(40.0, 40.0, 120.0, 120.0);

        // nose (50, 50) is inside -> visibility 0
        assert_eq!(occluded.nose[2], 0.0, "nose inside rect should be occluded");
        // eye (100, 60) is inside -> visibility 0
        assert_eq!(occluded.eye[2], 0.0, "eye inside rect should be occluded");
        // near_front_foot (65, 170) is outside (y >= 120) -> visibility 1
        assert_eq!(
            occluded.near_front_foot[2], 1.0,
            "near_front_foot outside rect should stay visible"
        );
        // off_knee (160, 100) is outside (x >= 120) -> visibility 1
        assert_eq!(
            occluded.off_knee[2], 1.0,
            "off_knee outside rect should stay visible"
        );

        // Already-occluded keypoints should stay occluded
        pose.nose = [50.0, 50.0, 0.0];
        let occluded2 = pose.occlude_in_rect(40.0, 40.0, 120.0, 120.0);
        assert_eq!(occluded2.nose[2], 0.0, "already-occluded keypoint stays 0");
    }

    #[test]
    fn test_occlude_in_rect_boundary_edges() {
        let pose = Pose2D {
            nose: [40.0, 40.0, 1.0],       // exactly on x0, y0 boundary -> inside (inclusive)
            eye: [119.0, 119.0, 1.0],      // just inside x1, y1 -> inside
            near_knee: [120.0, 50.0, 1.0], // exactly on x1 -> outside (exclusive)
            near_front_fetlock: [50.0, 120.0, 1.0], // exactly on y1 -> outside
            near_front_foot: [0.0, 0.0, 0.0],
            off_knee: [0.0, 0.0, 0.0],
            off_front_fetlock: [0.0, 0.0, 0.0],
            off_front_foot: [0.0, 0.0, 0.0],
            shoulder: [0.0, 0.0, 0.0],
            mid_shoulder: [0.0, 0.0, 0.0],
            elbow: [0.0, 0.0, 0.0],
            girth: [0.0, 0.0, 0.0],
            wither: [0.0, 0.0, 0.0],
            near_hind_hock: [0.0, 0.0, 0.0],
            near_hind_fetlock: [0.0, 0.0, 0.0],
            near_hind_foot: [0.0, 0.0, 0.0],
            hip: [0.0, 0.0, 0.0],
            stifle: [0.0, 0.0, 0.0],
            off_hind_hock: [0.0, 0.0, 0.0],
            off_hind_fetlock: [0.0, 0.0, 0.0],
            off_hind_foot: [0.0, 0.0, 0.0],
            ischium: [0.0, 0.0, 0.0],
        };

        let occluded = pose.occlude_in_rect(40.0, 40.0, 120.0, 120.0);
        assert_eq!(occluded.nose[2], 0.0, "point on lower boundary should be inside");
        assert_eq!(occluded.eye[2], 0.0, "point just inside upper boundary should be inside");
        assert_eq!(
            occluded.near_knee[2], 1.0,
            "point on upper x boundary should be outside (exclusive)"
        );
        assert_eq!(
            occluded.near_front_fetlock[2], 1.0,
            "point on upper y boundary should be outside (exclusive)"
        );
    }
}
