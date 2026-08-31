//! DINOv3 vision-transformer backbone.
//!
//! Implements the patch embedding, register/class tokens, and stack of
//! self-attention + FFN blocks for the DINOv3 ViT variants (ViTS through
//! ViT7B). Pre-trained weights are loaded from safetensors with key
//! remapping handled by [`DINOv3::load_weights`].

use std::{error::Error, path::Path};

use image::ImageReader;

use burn::{
    config::Config,
    module::Param,
    nn::{
        LayerNorm, LayerNormConfig,
        conv::{Conv2d, Conv2dConfig},
    },
    prelude::*,
    store::{KeyRemapper, ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore},
};

use crate::{
    models::modules::{
        rope::RoPEConfig,
        self_attention::{
            FFNLayer, MLPConfig, SelfAttentionBlock, SelfAttentionBlockConfig, SwiGLUFFNConfig,
        },
    },
    utils::rgb_image_to_tensor,
};

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

#[derive(Debug, Config)]
pub enum DINOv3Type {
    DINOv3ViTS,
    DINOv3ViTSPlus,
    DINOv3ViTB,
    DINOv3ViTL,
    DINOv3ViTHPlus,
    DINOv3ViT7B,
}

impl DINOv3Type {
    /// Returns the architecture parameters (dimensions, depth, FFN type) for this variant.
    pub fn get_parameters<B: Backend>(&self, device: &B::Device) -> DINOv3Parameters<B> {
        match self {
            DINOv3Type::DINOv3ViTS => {
                let d_model = 384;
                let ffn_ratio = 4;
                DINOv3Parameters {
                    d_model: d_model,
                    n_heads: 6,
                    depth: 12,
                    ffn_layer: MLPConfig::new(d_model, d_model * ffn_ratio, d_model)
                        .init(device)
                        .into(),
                    qkv_bias: true,
                }
            }
            DINOv3Type::DINOv3ViTSPlus => {
                let d_model = 384;
                let ffn_ratio = 6;
                DINOv3Parameters {
                    d_model: d_model,
                    n_heads: 6,
                    depth: 12,
                    ffn_layer: SwiGLUFFNConfig::new(d_model, d_model * ffn_ratio, d_model, 8)
                        .init(device)
                        .into(),
                    qkv_bias: true,
                }
            }
            DINOv3Type::DINOv3ViTB => {
                let d_model = 768;
                let ffn_ratio = 4;
                DINOv3Parameters {
                    d_model: d_model,
                    n_heads: 12,
                    depth: 12,
                    ffn_layer: MLPConfig::new(d_model, d_model * ffn_ratio, d_model)
                        .init(device)
                        .into(),
                    qkv_bias: true,
                }
            }
            DINOv3Type::DINOv3ViTL => {
                let d_model = 1024;
                let ffn_ratio = 4;
                DINOv3Parameters {
                    d_model: d_model,
                    n_heads: 16,
                    depth: 24,
                    ffn_layer: MLPConfig::new(d_model, d_model * ffn_ratio, d_model)
                        .init(device)
                        .into(),
                    qkv_bias: true,
                }
            }
            DINOv3Type::DINOv3ViTHPlus => {
                let d_model = 1280;
                let ffn_ratio = 6;
                DINOv3Parameters {
                    d_model: d_model,
                    n_heads: 20,
                    depth: 32,
                    ffn_layer: SwiGLUFFNConfig::new(d_model, d_model * ffn_ratio, d_model, 8)
                        .init(device)
                        .into(),
                    qkv_bias: true,
                }
            }
            DINOv3Type::DINOv3ViT7B => {
                let d_model = 4096;
                let ffn_ratio = 3;
                DINOv3Parameters {
                    d_model: d_model,
                    n_heads: 32,
                    depth: 40,
                    ffn_layer: SwiGLUFFNConfig::new(d_model, d_model * ffn_ratio, d_model, 64)
                        .init(device)
                        .into(),
                    qkv_bias: false,
                }
            }
        }
    }
}

/// Architecture parameters for a DINOv3 variant.
pub struct DINOv3Parameters<B: Backend> {
    pub d_model: usize,
    pub n_heads: usize,
    pub depth: usize,
    pub ffn_layer: FFNLayer<B>,
    pub qkv_bias: bool,
}

/// Configuration for the DINOv3 backbone.
#[derive(Config, Debug)]
pub struct DINOv3Config {
    dinov3_type: DINOv3Type,
    #[config[default = 16]]
    patch_size: usize,
}

impl DINOv3Config {
    /// Build the backbone with the configured variant and patch size.
    pub fn init<B: Backend>(&self, device: &B::Device) -> DINOv3<B> {
        let dinov3_parameters = self.dinov3_type.get_parameters::<B>(device);
        let rope =
            RoPEConfig::new((dinov3_parameters.d_model / dinov3_parameters.n_heads).to_i64())
                .init::<B>(device);
        let mut self_attention_blocks =
            Vec::<SelfAttentionBlock<B>>::with_capacity(dinov3_parameters.depth);
        for _ in 0..dinov3_parameters.depth {
            let block =
                SelfAttentionBlockConfig::new(dinov3_parameters.d_model, dinov3_parameters.n_heads)
                    .init(
                        rope.clone(),
                        dinov3_parameters.ffn_layer.clone(),
                        dinov3_parameters.qkv_bias,
                        device,
                    );
            self_attention_blocks.push(block);
        }
        DINOv3 {
            patch_embedding: Conv2dConfig::new(
                [3, dinov3_parameters.d_model],
                [self.patch_size, self.patch_size],
            )
            .with_stride([16, 16])
            .init(device),
            class_token: Param::from_tensor(Tensor::<B, 3>::zeros(
                [1, 1, dinov3_parameters.d_model],
                device,
            )),
            register_tokens: Param::from_tensor(Tensor::<B, 3>::zeros(
                [1, 4, dinov3_parameters.d_model],
                device,
            )),
            mask_token: Param::from_tensor(Tensor::<B, 3>::zeros(
                [1, 1, dinov3_parameters.d_model],
                device,
            )),
            self_attention_blocks: self_attention_blocks,
            norm: LayerNormConfig::new(dinov3_parameters.d_model)
                .with_epsilon(1e-5)
                .init(device),
        }
    }
}

/// DINOv3 vision-transformer backbone.
#[derive(Module, Debug)]
pub struct DINOv3<B: Backend> {
    patch_embedding: Conv2d<B>,
    class_token: Param<Tensor<B, 3>>,
    register_tokens: Param<Tensor<B, 3>>,
    mask_token: Param<Tensor<B, 3>>,
    pub self_attention_blocks: Vec<SelfAttentionBlock<B>>,
    norm: LayerNorm<B>,
}

/// Output of the DINOv3 backbone, separating the special prefix tokens from patch tokens.
#[derive(Clone, Debug)]
pub struct DINOv3Output<B: Backend> {
    pub class_token: Tensor<B, 3>,
    pub register_tokens: Tensor<B, 3>,
    pub patch_tokens: Tensor<B, 4>,
}

impl<B: Backend> DINOv3<B> {
    /// Forward pass. Returns class, register, and patch tokens.
    pub fn forward(&self, mut images: Tensor<B, 4>) -> DINOv3Output<B> {
        images = normalize(images);
        let h_image = images.shape()[2];
        let w_image = images.shape()[3];
        let patch_size = self.patch_embedding.kernel_size[0];
        if h_image % patch_size != 0 {
            images = images
                .clone()
                .slice(s![.., .., ..(h_image - (h_image % patch_size)), ..]);
        }
        if w_image % patch_size != 0 {
            images = images
                .clone()
                .slice(s![.., .., .., ..(w_image - (w_image % patch_size))]);
        }
        let x = self.patch_embedding.forward(images);
        let h_patches = x.shape()[2];
        let w_patches = x.shape()[3];

        let x = x.flatten(2, 3).permute([0, 2, 1]); // [B, HW, d_model]
        let d_model = x.shape()[2];

        let n_class_tokens = self.class_token.shape()[1];
        let n_register_tokens = self.register_tokens.shape()[1];
        let mut x = Tensor::cat(
            vec![
                self.class_token
                    .val()
                    .expand([x.shape()[0], n_class_tokens, d_model]),
                self.register_tokens
                    .val()
                    .expand([x.shape()[0], n_register_tokens, d_model]),
                x,
            ],
            1,
        );
        for block in &self.self_attention_blocks {
            x = block.forward(x, h_patches, w_patches);
        }

        let x = self.norm.forward(x);
        let batch_size = x.shape()[0];
        let class_token = x.clone().slice(s![.., 0]);
        let register_tokens = x.clone().slice(s![.., 1..5]);
        let patch_tokens =
            x.slice(s![.., 5..])
                .reshape([batch_size, h_patches, w_patches, d_model]);
        DINOv3Output {
            class_token,
            register_tokens,
            patch_tokens,
        }
    }

    pub fn load_weights(&mut self, file: &Path) -> Result<(), Box<dyn Error>> {
        println!("Loading weights...");
        let mut remapper = KeyRemapper::new()
            .add_pattern(r"^embeddings\.cls_token", r"class_token")?
            .add_pattern(r"^embeddings\.register_tokens", r"register_tokens")?
            .add_pattern(r"^embeddings\.mask_token", r"mask_token")?
            .add_pattern(r"^embeddings\.patch_embeddings", r"patch_embedding")?
            .add_pattern(
                r"^layer\.(\d+)\.attention\.q_proj\.",
                r"self_attention_blocks.$1.attention.q.",
            )?
            .add_pattern(
                r"^layer\.(\d+)\.attention\.k_proj\.",
                r"self_attention_blocks.$1.attention.k.",
            )?
            .add_pattern(
                r"^layer\.(\d+)\.attention\.v_proj\.",
                r"self_attention_blocks.$1.attention.v.",
            )?
            .add_pattern(
                r"^layer\.(\d+)\.attention\.o_proj\.",
                r"self_attention_blocks.$1.attention.proj.",
            )?
            .add_pattern(
                r"^layer\.(\d+)\.layer_scale(\d+)\.lambda1",
                r"self_attention_blocks.$1.layer_scale$2.gamma",
            )?
            .add_pattern(
                r"^layer\.(\d+)\.norm1\.weight",
                r"self_attention_blocks.$1.norm1.gamma",
            )?
            .add_pattern(
                r"^layer\.(\d+)\.norm1\.bias",
                r"self_attention_blocks.$1.norm1.beta",
            )?
            .add_pattern(
                r"^layer\.(\d+)\.norm2\.weight",
                r"self_attention_blocks.$1.norm2.gamma",
            )?
            .add_pattern(
                r"^layer\.(\d+)\.norm2\.bias",
                r"self_attention_blocks.$1.norm2.beta",
            )?
            .add_pattern(r"^norm\.weight", r"norm.gamma")?
            .add_pattern(r"^norm\.bias", r"norm.beta")?;

        let ffn_layer = &self
            .self_attention_blocks
            .first()
            .unwrap()
            .ffn_layer;
        match ffn_layer {
            FFNLayer::MLP(_) => {
                remapper = remapper
                    .add_pattern(
                        r"^layer\.(\d+)\.mlp\.up_proj\.",
                        r"self_attention_blocks.$1.ffn_layer.MLP.fc1.",
                    )?
                    .add_pattern(
                        r"^layer\.(\d+)\.mlp\.down_proj\.",
                        r"self_attention_blocks.$1.ffn_layer.MLP.fc2.",
                    )?;
            }
            FFNLayer::SwiGLU(_) => {
                remapper = remapper
                    .add_pattern(
                        r"^layer\.(\d+)\.mlp\.gate_proj\.",
                        r"self_attention_blocks.$1.ffn_layer.SwiGLU.w1.",
                    )?
                    .add_pattern(
                        r"^layer\.(\d+)\.mlp\.up_proj\.",
                        r"self_attention_blocks.$1.ffn_layer.SwiGLU.w2.",
                    )?
                    .add_pattern(
                        r"^layer\.(\d+)\.mlp\.down_proj\.",
                        r"self_attention_blocks.$1.ffn_layer.SwiGLU.w3.",
                    )?;
            }
        }

        let mut store: SafetensorsStore = SafetensorsStore::from_file(file)
            .with_from_adapter(PyTorchToBurnAdapter)
            .remap(remapper);

        let result = self.load_from(&mut store).unwrap();
        assert!(result.skipped.is_empty());
        assert!(result.unused.is_empty());

        println!("DINOv3 weights loaded successfully");
        Ok(())
    }

    pub fn inference(&self, image_file: &Path, device: &B::Device) -> DINOv3Output<B> {
        let img = ImageReader::open(image_file).unwrap().decode().unwrap();
        let img = rgb_image_to_tensor(img, device);
        let img = img.unsqueeze::<4>();
        let output = self.forward(img);
        output
    }
}

pub(crate) fn normalize<B: Backend>(image: Tensor<B, 4>) -> Tensor<B, 4> {
    // BCHW
    let mean: Tensor<B, 1> = Tensor::from_data(MEAN, &image.device());
    let mean = mean.unsqueeze::<4>().swap_dims(1, 3);
    let std: Tensor<B, 1> = Tensor::from_data(STD, &image.device());
    let std = std.unsqueeze::<4>().swap_dims(1, 3);
    image.sub(mean).div(std)
}
#[cfg(test)]
mod test {
    use super::*;
    use burn::backend::LibTorch;

    type Backend = LibTorch;

    #[test]
    fn test_dino_v3() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        // let device = Default::default();
        let dino_v3: DINOv3<Backend> = DINOv3Config::new(DINOv3Type::DINOv3ViTSPlus).init(&device);
        let x = Tensor::<Backend, 4>::random(
            [8, 3, 224, 224],
            burn::tensor::Distribution::Uniform(0., 1.),
            &device,
        );
        let output = dino_v3.forward(x);
        assert!(
            output.class_token.shape() == Shape::new([8, 1, 384])
                && output.register_tokens.shape() == Shape::new([8, 4, 384])
                && output.patch_tokens.shape() == Shape::new([8, 14, 14, 384])
        )
    }

    #[test]
    fn test_load_dinov3_vitsplus_weights() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let mut dino_v3: DINOv3<Backend> =
            DINOv3Config::new(DINOv3Type::DINOv3ViTSPlus).init(&device);

        let weight_path = Path::new("src/weights/DINOv3-ViTSPlus/model.safetensors");

        // Test that weights can be loaded without error
        let result = dino_v3.load_weights(weight_path);
        assert!(
            result.is_ok(),
            "Failed to load DINOv3ViTSPlus weights: {:?}",
            result
        );

        // Test that after loading weights, forward pass still works
        let x = Tensor::<Backend, 4>::random(
            [1, 3, 224, 224],
            burn::tensor::Distribution::Uniform(0., 1.),
            &device,
        );
        let output = dino_v3.forward(x);
        assert!(
            output.class_token.shape() == Shape::new([1, 1, 384])
                && output.register_tokens.shape() == Shape::new([1, 4, 384])
                && output.patch_tokens.shape() == Shape::new([1, 14, 14, 384])
        );
    }
}
