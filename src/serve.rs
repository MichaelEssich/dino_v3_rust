//! HTTP inference server (axum).
//!
//! Exposes `/health` and `/infer` endpoints. `/infer` accepts a raw image
//! body in any format supported by the `image` crate and returns an
//! annotated PNG with detected poses.

use std::error::Error;
use std::path::Path;
use std::sync::{Arc, Mutex};

use axum::{
    Router,
    body::Body,
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    response::Response,
    routing::get,
};
use burn::prelude::*;

use crate::datasets::horse10::resize_image;
use crate::metrics::image_plot_metric::{HORSE10_SKELETON, draw_keypoints, draw_skeleton};
use crate::models::{
    backbones::dinov3::DINOv3Type,
    heads::keypoint2d_head::multi_subject_inference,
    keypoint2d_model::{Keypoint2DModel, Keypoint2DModelConfig},
};
use crate::utils::rgb_image_to_tensor;

struct ServeState<B: Backend> {
    model: Mutex<Keypoint2DModel<B>>,
    image_size: usize,
    confidence_threshold: f32,
    center_threshold: f32,
    device: B::Device,
}

/// Start an HTTP inference server.
///
/// Loads the model once at startup and serves inference requests via HTTP.
/// POST /infer  -- send raw image bytes as the request body, receive an
///                 annotated PNG image as the response.
/// GET  /health -- returns "OK" with 200 status.
pub fn run_server<B: Backend + Send + Sync + 'static>(
    checkpoint: &Path,
    backbone_weights: Option<&Path>,
    image_size: usize,
    dinov3_type: DINOv3Type,
    use_lora: bool,
    lora_rank: usize,
    lora_alpha_ratio: f32,
    confidence_threshold: f32,
    center_threshold: f32,
    host: &str,
    port: u16,
    device: B::Device,
) -> Result<(), Box<dyn Error>>
where
    Keypoint2DModel<B>: Send,
{
    let config = Keypoint2DModelConfig {
        dinov3_type,
        dino_v3_weights: backbone_weights.map(|p| p.to_path_buf()),
        head_weights: None,
        model_weights: Some(checkpoint.to_path_buf()),
        use_lora,
        lora_rank,
        lora_alpha_ratio,
        lora_dropout: 0.0,
        n_keypoints: 22,
    };

    println!("Loading model from checkpoint: {:?}", checkpoint);
    let model = config.init::<B>(&device);
    println!("Model loaded successfully");

    let state = Arc::new(ServeState {
        model: Mutex::new(model),
        image_size,
        confidence_threshold,
        center_threshold,
        device,
    });

    let app = Router::new()
        .route("/health", get(health_handler))
        .route(
            "/infer",
            axum::routing::post(infer_handler::<B>),
        )
        .layer(DefaultBodyLimit::max(50 * 1024 * 1024))
        .with_state(state);

    let addr = format!("{}:{}", host, port);
    println!("Server listening on http://{}", addr);

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;

    rt.block_on(async {
        let listener = tokio::net::TcpListener::bind(&addr)
            .await
            .unwrap_or_else(|e| panic!("Failed to bind to {}: {}", addr, e));
        axum::serve(listener, app)
            .await
            .unwrap_or_else(|e| panic!("Server error: {}", e));
    });

    Ok(())
}

async fn health_handler() -> &'static str {
    "OK"
}

async fn infer_handler<B: Backend + Send + Sync + 'static>(
    State(state): State<Arc<ServeState<B>>>,
    bytes: axum::body::Bytes,
) -> Response
where
    Keypoint2DModel<B>: Send,
{
    let img = match image::load_from_memory(&bytes) {
        Ok(img) => img,
        Err(e) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                &format!("Failed to decode image: {}", e),
            );
        }
    };

    let state = state.clone();

    let result = tokio::task::spawn_blocking(move || -> Result<Vec<u8>, String> {
        let model = state
            .model
            .lock()
            .map_err(|e| format!("Failed to lock model: {}", e))?;

        let (resized, _orig_size) = resize_image(img, (state.image_size, state.image_size));

        let tensor = rgb_image_to_tensor::<B>(resized.clone(), &state.device);
        let tensor = tensor.unsqueeze::<4>();

        let model_output = model.forward(tensor);

        let n_kp = model_output.shape()[1] - crate::models::heads::keypoint2d_head::extra_channels(0);
        let all_poses = multi_subject_inference(
            &model_output,
            n_kp,
            state.confidence_threshold,
            state.center_threshold,
            &state.device,
        );

        let output_height = model_output.shape()[2] as f32;
        let output_width = model_output.shape()[3] as f32;
        let scale_x = state.image_size as f32 / output_width;
        let scale_y = state.image_size as f32 / output_height;

        let mut rgb = resized.to_rgb8();
        let colors = [
            [255, 0, 0],
            [0, 0, 255],
            [0, 255, 0],
            [255, 255, 0],
            [255, 0, 255],
            [0, 255, 255],
            [128, 0, 0],
            [0, 128, 0],
        ];

        let poses = &all_poses[0];
        for (i, pose) in poses.iter().enumerate() {
            let color = colors[i % colors.len()];
            let scaled_keypoints: Vec<[f32; 3]> = pose
                .keypoints
                .iter()
                .map(|kp| [kp[0] * scale_x, kp[1] * scale_y, kp[2]])
                .collect();
            draw_skeleton(
                &mut rgb,
                &scaled_keypoints,
                color,
                Some(state.confidence_threshold),
                HORSE10_SKELETON,
            );
            draw_keypoints(
                &mut rgb,
                &scaled_keypoints,
                color,
                3,
                Some(state.confidence_threshold),
            );
        }

        let mut png_bytes = Vec::new();
        let mut cursor = std::io::Cursor::new(&mut png_bytes);
        image::DynamicImage::ImageRgb8(rgb)
            .write_to(&mut cursor, image::ImageFormat::Png)
            .map_err(|e| format!("Failed to encode PNG: {}", e))?;

        Ok(png_bytes)
    })
    .await;

    match result {
        Ok(Ok(png_bytes)) => Response::builder()
            .status(StatusCode::OK)
            .header("Content-Type", "image/png")
            .body(Body::from(png_bytes))
            .unwrap(),
        Ok(Err(e)) => error_response(StatusCode::INTERNAL_SERVER_ERROR, &e),
        Err(e) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("Task failed: {}", e),
        ),
    }
}

fn error_response(status: StatusCode, msg: &str) -> Response {
    Response::builder()
        .status(status)
        .header("Content-Type", "text/plain")
        .body(Body::from(msg.to_string()))
        .unwrap()
}
