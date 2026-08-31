//! Image and tensor utilities.
//!
//! Conversions between `image` crate types and Burn tensors, plus helpers
//! for image resizing, heatmap coloring, and directory management.

use std::{
    fs::{create_dir_all, remove_dir_all},
    path::Path,
};

use burn::prelude::*;
use image::{DynamicImage, GenericImageView, Pixel, Rgb, RgbImage};

pub fn rgb_image_to_tensor<B: Backend>(image: DynamicImage, device: &B::Device) -> Tensor<B, 3> {
    // Convert to RGB8 format (3 channels: R, G, B)
    let rgb: RgbImage = image.to_rgb8();
    let (width, height) = rgb.dimensions();

    // Get raw pixel data as a flat vector of u8 values
    let pixels: Vec<u8> = rgb.into_vec();

    // Shape: [height, width, channels] for NHWC format
    let shape = Shape::new([height as usize, width as usize, 3]);

    // Create TensorData and then Tensor
    let data = TensorData::new(pixels, shape);
    Tensor::from_data(data, device)
        .div_scalar(255.)
        .permute([2, 0, 1])
}

#[allow(dead_code)]
pub fn tensor_to_rgb_image<B: Backend>(tensor: Tensor<B, 3>) -> DynamicImage {
    // Get tensor data as Vec<f32>
    let data = tensor
        .permute([1, 2, 0])
        .mul_scalar(255)
        .clamp_min(0)
        .clamp_max(255)
        .into_data();
    let bytes: Vec<u8> = data.clone().into_vec().unwrap();

    let shape = data.shape;
    let height = shape[0] as u32;
    let width = shape[1] as u32;

    // Create RGB image buffer
    let img = RgbImage::from_raw(width, height, bytes).expect("Invalid image dimensions");

    DynamicImage::ImageRgb8(img)
}

/// Compute cosine similarity between a patch token at position (x, y) and all other patch tokens.
///
/// # Arguments
/// * `patch_tokens` - Tensor of shape [batch, h_patches, w_patches, d_model]
/// * `x` - x-coordinate (column index) of the reference patch
/// * `y` - y-coordinate (row index) of the reference patch
///
/// # Returns
/// Tensor of shape [batch, h_patches, w_patches] with cosine similarity values in [-1, 1]
pub fn cosine_similarity_at_patch<B: Backend>(
    patch_tokens: Tensor<B, 4>,
    x: usize,
    y: usize,
) -> Tensor<B, 3> {
    let batch_size = patch_tokens.shape()[0];
    let h_patches = patch_tokens.shape()[1];
    let w_patches = patch_tokens.shape()[2];
    let d_model = patch_tokens.shape()[3];

    // Extract the reference patch token at position (x, y): shape [batch, d_model]
    let ref_token = patch_tokens
        .clone()
        .slice(s![.., y, x, ..])
        .reshape([batch_size, d_model]);

    // Normalize all patch tokens along the last dimension: shape [batch, h_patches, w_patches, d_model]
    let norms = patch_tokens
        .clone()
        .powf_scalar(2.0)
        .sum_dim(3)
        .sqrt()
        .add_scalar(1e-8);
    let normalized = patch_tokens.clone().div(norms.unsqueeze::<4>());

    // Normalize reference token: shape [batch, d_model]
    let ref_norm = ref_token
        .clone()
        .powf_scalar(2.0)
        .sum_dim(1)
        .sqrt()
        .add_scalar(1e-8);
    let ref_normalized = ref_token.div(ref_norm.unsqueeze::<2>());

    // Compute dot product between normalized ref_token and all normalized patch tokens
    // ref_normalized: [batch, d_model] -> [batch, 1, d_model]
    // normalized:     [batch, h_patches, w_patches, d_model] -> flatten to [batch, h_patches * w_patches, d_model]
    // Result:         [batch, h_patches * w_patches]
    let normalized_flat = normalized.flatten::<3>(1, 2); // [batch, h_patches * w_patches, d_model]
    let similarity_flat = ref_normalized
        .reshape([batch_size, 1, d_model])
        .mul(normalized_flat)
        .sum_dim(2); // [batch, h_patches * w_patches]

    // Reshape back to [batch, h_patches, w_patches]
    similarity_flat.reshape([batch_size, h_patches, w_patches])
}

/// Overlay interpolated similarity map onto the original image.
///
/// # Arguments
/// * `similarity` - Tensor of shape [batch, h_patches, w_patches] with cosine similarity values in [-1, 1]
/// * `original_image` - The original image before any cropping
/// * `cropped_width` - Width of the image after model cropping (h_patches * patch_size)
/// * `cropped_height` - Height of the image after model cropping (w_patches * patch_size)
/// * `crop_offset` - Optional offset (x, y) that was applied during cropping, defaults to centering
///
/// # Returns
/// DynamicImage with the similarity heatmap overlaid on the original image.
/// The similarity values are normalized to [0, 1] and overlaid with a heatmap colormap.
pub fn overlay_similarity_on_image<B: Backend>(
    similarity: Tensor<B, 3>,
    original_image: DynamicImage,
    cropped_width: usize,
    cropped_height: usize,
    crop_offset: Option<(usize, usize)>, // (x_offset, y_offset)
) -> DynamicImage {
    // Get dimensions
    let h_patches = similarity.shape()[1];
    let w_patches = similarity.shape()[2];

    let orig_width = original_image.width() as usize;
    let orig_height = original_image.height() as usize;

    // Calculate patch size from cropped dimensions
    let patch_width = cropped_width / w_patches;
    let patch_height = cropped_height / h_patches;

    // Determine the position to place the similarity overlay
    let (start_x, start_y) = crop_offset.unwrap_or((0, 0));

    // Ensure we don't go out of bounds
    let overlay_width = std::cmp::min(cropped_width, orig_width - start_x);
    let overlay_height = std::cmp::min(cropped_height, orig_height - start_y);

    // Normalize similarity to [0, 1] range for visualization
    // Normalize based on actual min/max to get full contrast
    let sim_2d = similarity.clone().slice(s![0, .., ..]); // Take first batch
    let sim_min = sim_2d.clone().min();
    let sim_max = sim_2d.clone().max();
    let sim_min_val = sim_min.clone().into_scalar();
    let sim_max_val = sim_max.clone().into_scalar();
    let range = sim_max_val.to_f32() - sim_min_val.to_f32();

    // Handle edge case: if all values are the same, use 0.5 (neutral) for all
    let normalized_sim = if range.abs() < 1e-8 {
        // All patches have identical similarity - no spatial variation
        // Return constant 0.5 (midpoint of heatmap) to indicate uniform similarity
        sim_2d.clone().sub_scalar(sim_min_val).add_scalar(0.5)
    } else {
        sim_2d.clone().sub_scalar(sim_min_val).div_scalar(range)
    };

    // Convert normalized similarity tensor to CPU vector for processing
    let sim_values = normalized_sim.to_data().to_vec::<f32>().unwrap();

    // Convert original image to RGB8 and then to f32 using bulk operations
    let rgb8 = original_image.to_rgb8();
    let raw = rgb8.into_raw();
    let result_vec: Vec<f32> = raw.iter().map(|&p| p as f32 / 255.0).collect();
    let mut result_buffer = image::ImageBuffer::from_vec(orig_width as u32, orig_height as u32, result_vec).unwrap();

    // Apply heatmap coloring to the patch area with bilinear interpolation
    for y in 0..overlay_height {
        for x in 0..overlay_width {
            // Calculate floating point patch coordinates
            let patch_x_f = x as f32 / patch_width as f32;
            let patch_y_f = y as f32 / patch_height as f32;

            // Get integer coordinates and fractional parts
            let patch_x0 = patch_x_f.floor() as usize;
            let patch_y0 = patch_y_f.floor() as usize;
            let patch_x1 = (patch_x0 + 1).min(w_patches - 1);
            let patch_y1 = (patch_y0 + 1).min(h_patches - 1);
            let frac_x = patch_x_f - patch_x0 as f32;
            let frac_y = patch_y_f - patch_y0 as f32;

            // Get the 4 surrounding similarity values
            let sim_00 = sim_values[patch_y0 * w_patches + patch_x0];
            let sim_01 = sim_values[patch_y0 * w_patches + patch_x1];
            let sim_10 = sim_values[patch_y1 * w_patches + patch_x0];
            let sim_11 = sim_values[patch_y1 * w_patches + patch_x1];

            // Bilinear interpolation
            let sim_value = sim_00 * (1.0 - frac_x) * (1.0 - frac_y)
                + sim_01 * frac_x * (1.0 - frac_y)
                + sim_10 * (1.0 - frac_x) * frac_y
                + sim_11 * frac_x * frac_y;

            // Convert similarity value to heatmap color
            let heat_color = heatmap_color(sim_value);

            // Blend with original image: 50% original + 50% heatmap
            let blend_factor = 0.5;
            let original_pixel =
                original_image.get_pixel((start_x + x) as u32, (start_y + y) as u32);
            let orig_rgb = original_pixel.to_rgb();

            // Convert to f32 and normalize to [0, 1]
            let orig_r = orig_rgb[0] as f32 / 255.0;
            let orig_g = orig_rgb[1] as f32 / 255.0;
            let orig_b = orig_rgb[2] as f32 / 255.0;

            let blended_r = orig_r * (1.0 - blend_factor) + heat_color[0] * blend_factor;
            let blended_g = orig_g * (1.0 - blend_factor) + heat_color[1] * blend_factor;
            let blended_b = orig_b * (1.0 - blend_factor) + heat_color[2] * blend_factor;

            result_buffer.put_pixel(
                (start_x + x) as u32,
                (start_y + y) as u32,
                image::Rgb([blended_r, blended_g, blended_b]),
            );
        }
    }

    DynamicImage::ImageRgb32F(result_buffer)
}

/// Convert a normalized value [0, 1] to a heatmap color RGB tuple
/// Gradient: Blue (0.0) -> Cyan -> Green -> Yellow -> Red (1.0)
pub fn heatmap_color(value: f32) -> [f32; 3] {
    let value = value.clamp(0.0, 1.0);

    // Red channel: increases from 0 to 1
    let r = value;

    // Green channel: peaks at 0.5 (full green), lower at edges
    let g = if value < 0.5 {
        value * 2.0
    } else {
        (1.0 - value) * 2.0
    };

    // Blue channel: decreases from 1 to 0
    let b = 1.0 - value;

    [r, g, b]
}

/// Simplified version that creates a heatmap image from similarity tensor
/// This version handles the upscaling and returns just the heatmap
pub fn create_similarity_heatmap<B: Backend>(
    similarity: Tensor<B, 3>,
    target_width: usize,
    target_height: usize,
) -> DynamicImage {
    // Extract the first batch item (assuming batch_size = 1)
    let sim_2d = similarity.clone().slice(s![0, .., ..]);

    // Normalize similarity to [0, 1] range based on actual min/max
    let sim_min = sim_2d.clone().min();
    let sim_max = sim_2d.clone().max();
    let sim_min_val = sim_min.clone().into_scalar();
    let sim_max_val = sim_max.clone().into_scalar();
    let range = sim_max_val.to_f32() - sim_min_val.to_f32();

    // Handle edge case: if all values are the same, use 0.5 (neutral) for all
    let normalized_sim = if range.abs() < 1e-8 {
        // All patches have identical similarity - no spatial variation
        // Return constant 0.5 (midpoint of heatmap) to indicate uniform similarity
        sim_2d.clone().sub_scalar(sim_min_val).add_scalar(0.5)
    } else {
        sim_2d.clone().sub_scalar(sim_min_val).div_scalar(range)
    };

    // Upsample the normalized similarity tensor using GPU-accelerated bilinear interpolation
    // Reshape to [1, 1, h_patches, w_patches] for Interpolate2d
    let normalized_sim_4d = normalized_sim.clone().unsqueeze::<4>().unsqueeze::<4>();
    
    // Create interpolation module with bilinear mode
    use burn::nn::interpolate::Interpolate2dConfig;
    use burn::nn::interpolate::InterpolateMode;
    
    let interpolate = Interpolate2dConfig::new()
        .with_output_size(Some([target_height, target_width]))
        .with_mode(InterpolateMode::Linear)
        .with_align_corners(true)
        .init();
    
    // Perform upsampling on GPU
    let upsampled = interpolate.forward(normalized_sim_4d);
    
    // Remove batch and channel dimensions: [1, 1, target_height, target_width] -> [target_height, target_width]
    let upsampled_2d = upsampled.slice(s![0, 0, .., ..]);
    
    // Convert to CPU vector
    let upsampled_values = upsampled_2d.to_data().to_vec::<f32>().unwrap();

    // Create heatmap image
    let mut heatmap_buffer =
        image::ImageBuffer::<Rgb<f32>, Vec<f32>>::new(target_width as u32, target_height as u32);

    // Apply heatmap coloring for each pixel
    for y in 0..target_height {
        for x in 0..target_width {
            let pixel_idx = y * target_width + x;
            let sim_value = upsampled_values[pixel_idx].clamp(0.0, 1.0);
            let heat_color = heatmap_color(sim_value);
            heatmap_buffer.put_pixel(
                x as u32,
                y as u32,
                Rgb([heat_color[0], heat_color[1], heat_color[2]]),
            );
        }
    }

    DynamicImage::ImageRgb32F(heatmap_buffer)
}

pub(crate) fn remove_and_create_dir(dir: &Path) {
    remove_dir_all(dir).ok();
    create_dir_all(dir).unwrap();
}
