//! Image and video inference.
//!
//! Runs the trained keypoint model on a single image or a video file (via
//! `ffmpeg-next` when the `video` feature is enabled), then renders the
//! detected poses onto the output using the multi-subject inference pipeline.

use std::error::Error;
use std::path::Path;

use burn::prelude::*;

use crate::datasets::horse10::resize_image;
use crate::metrics::image_plot_metric::{
    HORSE10_SKELETON, draw_keypoints, draw_skeleton,
};
use crate::models::backbones::dinov3::DINOv3Type;
use crate::models::heads::keypoint2d_head::multi_subject_inference;
use crate::models::keypoint2d_model::Keypoint2DModelConfig;
use crate::utils::rgb_image_to_tensor;

#[cfg(feature = "video")]
use crate::models::keypoint2d_model::Keypoint2DModel;
#[cfg(feature = "video")]
use image::{DynamicImage, RgbImage};

/// File extensions that are treated as video input.
const VIDEO_EXTENSIONS: &[&str] = &[
    "mp4", "avi", "mov", "mkv", "webm", "flv", "wmv", "m4v", "mpg", "mpeg", "ts", "3gp",
];

/// Returns true if the path has a video file extension.
pub fn is_video_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| {
            VIDEO_EXTENSIONS
                .iter()
                .any(|v| v.eq_ignore_ascii_case(e))
        })
        .unwrap_or(false)
}

/// Build the model config struct used by both image and video inference.
fn build_config(
    dinov3_type: DINOv3Type,
    backbone_weights: Option<&Path>,
    checkpoint: &Path,
    use_lora: bool,
    lora_rank: usize,
    lora_alpha_ratio: f32,
) -> Keypoint2DModelConfig {
    Keypoint2DModelConfig {
        dinov3_type,
        dino_v3_weights: backbone_weights.map(|p| p.to_path_buf()),
        head_weights: None,
        model_weights: Some(checkpoint.to_path_buf()),
        use_lora,
        lora_rank,
        lora_alpha_ratio,
        lora_dropout: 0.0,
        n_keypoints: 22,
    }
}

const SUBJECT_COLORS: [[u8; 3]; 8] = [
    [255, 0, 0],   // red
    [0, 0, 255],   // blue
    [0, 255, 0],   // green
    [255, 255, 0], // yellow
    [255, 0, 255], // magenta
    [0, 255, 255], // cyan
    [128, 0, 0],   // dark red
    [0, 128, 0],   // dark green
];

/// Run the model on a single image and draw pose annotations.
///
#[cfg(feature = "video")]
/// Shared per-frame core used by video inference.
/// Draws annotations on the **original-resolution** image by remapping
/// keypoint coordinates from heatmap space through the inverse letterbox
/// transform, avoiding black padding bars in the output.
fn process_frame<B: Backend>(
    model: &Keypoint2DModel<B>,
    img: DynamicImage,
    image_size: usize,
    confidence_threshold: f32,
    center_threshold: f32,
    device: &B::Device,
) -> RgbImage {
    let orig_width = img.width();
    let orig_height = img.height();

    // Compute the letterbox transform parameters (must match resize_image)
    let scale = (image_size as f32 / orig_width as f32)
        .min(image_size as f32 / orig_height as f32);
    let new_width = (orig_width as f32 * scale).round() as u32;
    let new_height = (orig_height as f32 * scale).round() as u32;
    let pad_left = (image_size as u32 - new_width) / 2;
    let pad_top = (image_size as u32 - new_height) / 2;

    // Resize for model input (letterboxed to image_size x image_size)
    let (resized, _orig_size) = resize_image(img.clone(), (image_size, image_size));

    let tensor = rgb_image_to_tensor::<B>(resized, device);
    let tensor = tensor.unsqueeze::<4>();
    let model_output = model.forward(tensor);

    let n_kp = model_output.shape()[1] - crate::models::heads::keypoint2d_head::extra_channels(0);
    let all_poses = multi_subject_inference(
        &model_output,
        n_kp,
        confidence_threshold,
        center_threshold,
        device,
    );

    // Heatmap -> letterbox image scale
    let output_height = model_output.shape()[2] as f32;
    let output_width = model_output.shape()[3] as f32;
    let hm_scale_x = image_size as f32 / output_width;
    let hm_scale_y = image_size as f32 / output_height;

    // Draw annotations on the original-resolution image
    let mut rgb = img.to_rgb8();
    let poses = &all_poses[0];

    for (i, pose) in poses.iter().enumerate() {
        let color = SUBJECT_COLORS[i % SUBJECT_COLORS.len()];
        // Map keypoints from heatmap space -> letterbox space -> original image space
        let scaled_keypoints: Vec<[f32; 3]> = pose
            .keypoints
            .iter()
            .map(|kp| {
                let x_lb = kp[0] * hm_scale_x;
                let y_lb = kp[1] * hm_scale_y;
                let x_orig = (x_lb - pad_left as f32) / scale;
                let y_orig = (y_lb - pad_top as f32) / scale;
                [x_orig, y_orig, kp[2]]
            })
            .collect();
        draw_skeleton(
            &mut rgb,
            &scaled_keypoints,
            color,
            Some(confidence_threshold),
            HORSE10_SKELETON,
        );
        draw_keypoints(
            &mut rgb,
            &scaled_keypoints,
            color,
            3,
            Some(confidence_threshold),
        );
    }

    rgb
}

/// Run multi-subject keypoint inference on a single image and save a visualization.
///
/// Uses hybrid center detection + keypoint->center offset grouping: detects subject
/// centers from the center heatmap, detects keypoint peaks, reads offsets to predict
/// each keypoint's subject center, and assigns keypoints to the nearest center peak.
///
/// # Arguments
/// * `checkpoint` - Path to the trained model checkpoint (.mpk file)
/// * `backbone_weights` - Optional path to DINOv3 backbone weights (safetensors)
/// * `input_image` - Path to the input image
/// * `output_image` - Path where the output visualization will be saved
/// * `image_size` - Size to resize the image to (square)
/// * `use_lora` - Whether LoRA adapters were used during training
/// * `lora_rank` - LoRA rank (must match training)
/// * `lora_alpha_ratio` - LoRA alpha ratio (must match training)
/// * `confidence_threshold` - Minimum confidence for drawing keypoints/skeleton
/// * `device` - Device to run inference on
pub fn run_inference<B: Backend>(
    checkpoint: &Path,
    backbone_weights: Option<&Path>,
    input_image: &Path,
    output_image: &Path,
    image_size: usize,
    dinov3_type: DINOv3Type,
    use_lora: bool,
    lora_rank: usize,
    lora_alpha_ratio: f32,
    confidence_threshold: f32,
    center_threshold: f32,
    device: &B::Device,
) -> Result<(), Box<dyn Error>> {
    let config = build_config(
        dinov3_type,
        backbone_weights,
        checkpoint,
        use_lora,
        lora_rank,
        lora_alpha_ratio,
    );

    println!("Loading model from checkpoint: {:?}", checkpoint);
    let model = config.init::<B>(device);
    println!("Model loaded successfully");

    println!("Loading input image: {:?}", input_image);
    let img = image::ImageReader::open(input_image)?
        .with_guessed_format()?
        .decode()?;
    let (resized, _orig_size) = resize_image(img, (image_size, image_size));
    let tensor = rgb_image_to_tensor::<B>(resized.clone(), device);
    let tensor = tensor.unsqueeze::<4>();
    let model_output = model.forward(tensor);

    let n_kp = model_output.shape()[1] - crate::models::heads::keypoint2d_head::extra_channels(0);

    // Multi-subject keypoint extraction via hybrid center + offset grouping
    let all_poses = multi_subject_inference(
        &model_output,
        n_kp,
        confidence_threshold,
        center_threshold,
        device,
    );

    let poses = &all_poses[0];
    println!("Detected {} subject(s)", poses.len());

    // Scale factor from heatmap-space to image-space
    let output_height = model_output.shape()[2] as f32;
    let output_width = model_output.shape()[3] as f32;
    let scale_x = image_size as f32 / output_width;
    let scale_y = image_size as f32 / output_height;

    // Create visualization with keypoints and skeleton
    let mut rgb = resized.to_rgb8();

    for (i, pose) in poses.iter().enumerate() {
        let color = SUBJECT_COLORS[i % SUBJECT_COLORS.len()];
        let scaled_keypoints: Vec<[f32; 3]> = pose
            .keypoints
            .iter()
            .map(|kp| [kp[0] * scale_x, kp[1] * scale_y, kp[2]])
            .collect();
        draw_skeleton(
            &mut rgb,
            &scaled_keypoints,
            color,
            Some(confidence_threshold),
            HORSE10_SKELETON,
        );
        draw_keypoints(
            &mut rgb,
            &scaled_keypoints,
            color,
            3,
            Some(confidence_threshold),
        );

        println!("  Subject {}: {} keypoints above threshold", i, {
            let mut count = 0;
            for kp in &scaled_keypoints {
                if kp[2] >= confidence_threshold {
                    count += 1;
                }
            }
            count
        });
        for (j, kp) in scaled_keypoints.iter().enumerate() {
            if kp[2] >= confidence_threshold {
                println!(
                    "    Keypoint {:2}: ({:6.1}, {:6.1}) confidence: {:.3}",
                    j, kp[0], kp[1], kp[2]
                );
            }
        }
    }

    // Save output image
    image::DynamicImage::ImageRgb8(rgb).save(output_image)?;
    println!("Output saved to: {:?}", output_image);

    Ok(())
}

#[cfg(feature = "video")]
/// Convert an ffmpeg RGB24 frame to an `image::RgbImage`.
///
/// Handles stride (row padding) by copying row-by-row.
fn frame_to_rgb_image(frame: &ffmpeg_next::frame::Video) -> RgbImage {
    let w = frame.width();
    let h = frame.height();
    let stride = frame.stride(0);
    let data = frame.data(0);
    let row_len = (w as usize) * 3;

    let mut pixels = Vec::with_capacity(row_len * h as usize);
    for y in 0..h as usize {
        let start = y * stride;
        pixels.extend_from_slice(&data[start..start + row_len]);
    }

    RgbImage::from_raw(w, h, pixels).expect("failed to construct RgbImage from frame data")
}

#[cfg(feature = "video")]
/// Copy `RgbImage` pixel data into an ffmpeg RGB24 frame (handling stride).
fn copy_rgb_to_frame(rgb: &RgbImage, frame: &mut ffmpeg_next::frame::Video) {
    let w = rgb.width();
    let h = rgb.height();
    let stride = frame.stride(0);
    let row_len = (w as usize) * 3;
    let raw = rgb.as_raw();

    let data = frame.data_mut(0);
    for y in 0..h as usize {
        let dst = y * stride;
        let src = y * row_len;
        data[dst..dst + row_len].copy_from_slice(&raw[src..src + row_len]);
    }
}

#[cfg(feature = "video")]
/// Run multi-subject keypoint inference on a video file and write an annotated
/// output video.
///
/// Decodes the input video frame-by-frame via FFmpeg (through the `ffmpeg-next`
/// crate), runs the model on each frame, draws pose annotations, scales the
/// annotated frame back to the original resolution, and encodes the result via
/// FFmpeg.
///
/// # Arguments
/// * `checkpoint` - Path to the trained model checkpoint (.mpk file)
/// * `backbone_weights` - Optional path to DINOv3 backbone weights (safetensors)
/// * `input_video` - Path to the input video
/// * `output_video` - Path where the output video will be saved
/// * `image_size` - Size to resize frames to for model input (square)
/// * `dinov3_type` - DINOv3 model variant
/// * `use_lora` - Whether LoRA adapters were used during training
/// * `lora_rank` - LoRA rank (must match training)
/// * `lora_alpha_ratio` - LoRA alpha ratio (must match training)
/// * `confidence_threshold` - Minimum confidence for drawing keypoints/skeleton
/// * `center_threshold` - Minimum center heatmap value for subject detection
/// * `device` - Device to run inference on
pub fn run_video_inference<B: Backend>(
    checkpoint: &Path,
    backbone_weights: Option<&Path>,
    input_video: &Path,
    output_video: &Path,
    image_size: usize,
    dinov3_type: DINOv3Type,
    use_lora: bool,
    lora_rank: usize,
    lora_alpha_ratio: f32,
    confidence_threshold: f32,
    center_threshold: f32,
    device: &B::Device,
) -> Result<(), Box<dyn Error>> {
    use ffmpeg_next as ffmpeg;

    let config = build_config(
        dinov3_type,
        backbone_weights,
        checkpoint,
        use_lora,
        lora_rank,
        lora_alpha_ratio,
    );

    println!("Loading model from checkpoint: {:?}", checkpoint);
    let model = config.init::<B>(device);
    println!("Model loaded successfully");

    ffmpeg::init()?;

    // --- Open input ---
    let mut ictx = ffmpeg::format::input(input_video)?;
    let input_stream = ictx
        .streams()
        .best(ffmpeg::media::Type::Video)
        .ok_or("no video stream found in input")?;
    let video_stream_index = input_stream.index();

    let decoder_ctx = ffmpeg::codec::context::Context::from_parameters(input_stream.parameters())?;
    let mut decoder = decoder_ctx.decoder().video()?;

    let in_width = decoder.width();
    let in_height = decoder.height();
    let in_time_base = input_stream.time_base();
    let in_frame_rate = input_stream.rate();

    println!(
        "Input video: {}x{} @ {:.2} fps (time_base={})",
        in_width, in_height, f64::from(in_frame_rate), in_time_base
    );

    // Decoder scaler: native format -> RGB24 (for converting to DynamicImage)
    let mut dec_scaler = ffmpeg::software::scaling::Context::get(
        decoder.format(),
        in_width,
        in_height,
        ffmpeg::util::format::Pixel::RGB24,
        in_width,
        in_height,
        ffmpeg::software::scaling::Flags::BILINEAR,
    )?;

    // --- Open output ---
    let mut octx = ffmpeg::format::output(output_video)?;

    let codec = ffmpeg::encoder::find(ffmpeg::codec::Id::H264)
        .ok_or("H264 encoder not found. Ensure FFmpeg is compiled with libx264.")?;

    let mut encoder = ffmpeg::codec::context::Context::new_with_codec(codec)
        .encoder()
        .video()?;

    encoder.set_width(in_width);
    encoder.set_height(in_height);
    encoder.set_format(ffmpeg::util::format::Pixel::YUV420P);
    encoder.set_frame_rate(Some(in_frame_rate));
    encoder.set_time_base(in_time_base);

    // Some containers (e.g. MP4) require global headers
    let global_header = octx
        .format()
        .flags()
        .contains(ffmpeg::format::Flags::GLOBAL_HEADER);
    if global_header {
        encoder.set_flags(ffmpeg::codec::Flags::GLOBAL_HEADER);
    }

    let mut opened_encoder = encoder.open()?;

    let mut ost = octx.add_stream(codec)?;
    ost.set_parameters(&opened_encoder);
    drop(ost);

    octx.write_header()?;
    let ost_time_base = octx.stream(0).unwrap().time_base();

    // Encoder scaler: RGB24 (annotated) -> YUV420P (for encoding)
    let mut enc_scaler = ffmpeg::software::scaling::Context::get(
        ffmpeg::util::format::Pixel::RGB24,
        in_width,
        in_height,
        ffmpeg::util::format::Pixel::YUV420P,
        in_width,
        in_height,
        ffmpeg::software::scaling::Flags::BILINEAR,
    )?;

    // Reusable RGB24 frame for annotated output (at original resolution)
    let mut out_rgb_frame = ffmpeg::frame::Video::empty();
    unsafe {
        out_rgb_frame.alloc(ffmpeg::util::format::Pixel::RGB24, in_width, in_height);
    }

    let mut frame_idx: usize = 0;

    // --- Process packets ---
    let mut packet = ffmpeg::Packet::empty();
    let mut decoded_frame = ffmpeg::frame::Video::empty();
    let mut yuv_frame = ffmpeg::frame::Video::empty();

    for (stream, pkt) in ictx.packets() {
        if stream.index() != video_stream_index {
            continue;
        }
        decoder.send_packet(&pkt)?;

        while decoder.receive_frame(&mut decoded_frame).is_ok() {
            // Convert decoded frame to RGB24
            let mut rgb_frame = ffmpeg::frame::Video::empty();
            dec_scaler.run(&decoded_frame, &mut rgb_frame)?;

            // Convert to DynamicImage and run model
            let rgb_image = frame_to_rgb_image(&rgb_frame);
            let img = DynamicImage::ImageRgb8(rgb_image);

            let annotated = process_frame(
                &model,
                img,
                image_size,
                confidence_threshold,
                center_threshold,
                device,
            );

            // annotated is already at original resolution; copy into RGB24 frame
            copy_rgb_to_frame(&annotated, &mut out_rgb_frame);

            // Convert RGB24 -> YUV420P for encoding
            enc_scaler.run(&out_rgb_frame, &mut yuv_frame)?;

            // Set PTS (preserve original timestamp, fall back to frame index)
            let pts = decoded_frame.timestamp().unwrap_or(frame_idx as i64);
            yuv_frame.set_pts(Some(pts));

            // Send to encoder
            opened_encoder.send_frame(&yuv_frame)?;

            // Receive encoded packets
            while opened_encoder.receive_packet(&mut packet).is_ok() {
                packet.set_stream(0);
                packet.rescale_ts(in_time_base, ost_time_base);
                packet.write_interleaved(&mut octx)?;
            }

            frame_idx += 1;
            if frame_idx % 10 == 0 || frame_idx == 1 {
                println!("Processed {} frames", frame_idx);
            }
        }
    }

    // Flush decoder
    decoder.send_eof()?;
    while decoder.receive_frame(&mut decoded_frame).is_ok() {
        let mut rgb_frame = ffmpeg::frame::Video::empty();
        dec_scaler.run(&decoded_frame, &mut rgb_frame)?;

        let rgb_image = frame_to_rgb_image(&rgb_frame);
        let img = DynamicImage::ImageRgb8(rgb_image);

        let annotated = process_frame(
            &model,
            img,
            image_size,
            confidence_threshold,
            center_threshold,
            device,
        );

        copy_rgb_to_frame(&annotated, &mut out_rgb_frame);
        enc_scaler.run(&out_rgb_frame, &mut yuv_frame)?;

        let pts = decoded_frame.timestamp().unwrap_or(frame_idx as i64);
        yuv_frame.set_pts(Some(pts));
        opened_encoder.send_frame(&yuv_frame)?;

        while opened_encoder.receive_packet(&mut packet).is_ok() {
            packet.set_stream(0);
            packet.rescale_ts(in_time_base, ost_time_base);
            packet.write_interleaved(&mut octx)?;
        }

        frame_idx += 1;
        if frame_idx % 10 == 0 || frame_idx == 1 {
            println!("Processed {} frames", frame_idx);
        }
    }

    // Flush encoder
    opened_encoder.send_eof()?;
    while opened_encoder.receive_packet(&mut packet).is_ok() {
        packet.set_stream(0);
        packet.rescale_ts(in_time_base, ost_time_base);
        packet.write_interleaved(&mut octx)?;
    }

    octx.write_trailer()?;

    println!(
        "Done: {} frames processed. Output saved to: {:?}",
        frame_idx, output_video
    );

    Ok(())
}

#[cfg(not(feature = "video"))]
pub fn run_video_inference<B: Backend>(
    _checkpoint: &Path,
    _backbone_weights: Option<&Path>,
    _input_video: &Path,
    _output_video: &Path,
    _image_size: usize,
    _dinov3_type: DINOv3Type,
    _use_lora: bool,
    _lora_rank: usize,
    _lora_alpha_ratio: f32,
    _confidence_threshold: f32,
    _center_threshold: f32,
    _device: &B::Device,
) -> Result<(), Box<dyn Error>> {
    Err(
        "Video inference is not available: the project was compiled without the 'video' feature \
         (ffmpeg-next dependency). Rebuild with `cargo run` (default features) or \
         `cargo run --features video` to enable video support."
            .into(),
    )
}
