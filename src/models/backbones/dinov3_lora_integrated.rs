//! DINOv3 backbone with integrated LoRA (Low-Rank Adaptation) adapters
//!
//! This module provides a version of DINOv3 where the Linear layers in the self-attention
//! modules are replaced with LinearWithLoRA layers, enabling trainable LoRA adapters
//! while keeping the original weights frozen.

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
    tensor::{module::attention, ops::AttentionModuleOptions},
};

use crate::{
    models::{
        backbones::dinov3::{DINOv3Output, DINOv3Type},
        modules::{
            lora::{
                FFNLayerLoRA, LinearWithLoRA, LinearWithLoRAConfig, LoRAConfig, MLPLoRAConfig,
                SwiGLUFFNLoRAConfig,
            },
            rope::{RoPE, RoPEConfig},
            self_attention::{LayerScale, LayerScaleConfig},
        },
    },
    utils::rgb_image_to_tensor,
};

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// DINOv3 with integrated LoRA configuration
#[derive(Config, Debug)]
pub struct DINOv3LoRAConfig {
    pub dinov3_type: DINOv3Type,
    #[config(default = 16)]
    pub patch_size: usize,
    /// LoRA configuration
    pub lora_config: LoRAConfig,
}

/// SelfAttention with LoRA-integrated Linear layers
#[derive(Module, Debug)]
pub struct SelfAttentionLoRA<B: Backend> {
    n_heads: usize,
    q: LinearWithLoRA<B>,
    k: LinearWithLoRA<B>,
    v: LinearWithLoRA<B>,
    rope: RoPE<B>,
    proj: LinearWithLoRA<B>,
}

/// SelfAttention with LoRA configuration
#[derive(Config, Debug)]
pub struct SelfAttentionLoRAConfig {
    d_model: usize,
    n_heads: usize,
    lora_config: LoRAConfig,
    qkv_bias: bool,
}

impl SelfAttentionLoRAConfig {
    pub fn create(d_model: usize, n_heads: usize, lora_config: LoRAConfig, qkv_bias: bool) -> Self {
        Self {
            d_model,
            n_heads,
            lora_config,
            qkv_bias,
        }
    }

    pub fn init<B: Backend>(&self, rope: RoPE<B>, device: &B::Device) -> SelfAttentionLoRA<B> {
        // Create LinearWithLoRA layers for each projection
        let q_config = LinearWithLoRAConfig::create(
            self.d_model,
            self.d_model,
            self.lora_config.rank,
            self.lora_config.alpha_ratio,
            self.lora_config.dropout,
        )
        .with_bias(self.qkv_bias);
        let k_config = LinearWithLoRAConfig::create(
            self.d_model,
            self.d_model,
            self.lora_config.rank,
            self.lora_config.alpha_ratio,
            self.lora_config.dropout,
        )
        .with_bias(false);
        let v_config = LinearWithLoRAConfig::create(
            self.d_model,
            self.d_model,
            self.lora_config.rank,
            self.lora_config.alpha_ratio,
            self.lora_config.dropout,
        )
        .with_bias(self.qkv_bias);
        let proj_config = LinearWithLoRAConfig::create(
            self.d_model,
            self.d_model,
            self.lora_config.rank,
            self.lora_config.alpha_ratio,
            self.lora_config.dropout,
        );

        SelfAttentionLoRA {
            n_heads: self.n_heads,
            q: q_config.init(device).freeze_base(),
            k: k_config.init(device).freeze_base(),
            v: v_config.init(device).freeze_base(),
            rope: rope,
            proj: proj_config.init(device).freeze_base(),
        }
    }
}

impl<B: Backend> SelfAttentionLoRA<B> {
    pub fn forward(&self, x: Tensor<B, 3>, h: usize, w: usize) -> Tensor<B, 3> {
        let x_shape = x.shape();
        let d_model = self.q.base.weight.shape()[0];

        // Apply LoRA-enabled linear layers
        let q = self.q.forward(x.clone()).reshape([
            x_shape[0],
            x_shape[1],
            self.n_heads,
            d_model / self.n_heads,
        ]);
        let k = self.k.forward(x.clone()).reshape([
            x_shape[0],
            x_shape[1],
            self.n_heads,
            d_model / self.n_heads,
        ]);
        let v = self.v.forward(x).reshape([
            x_shape[0],
            x_shape[1],
            self.n_heads,
            d_model / self.n_heads,
        ]);

        let q = q.permute([0, 2, 1, 3]); // [B, n_heads, N, d_heads]
        let k = k.permute([0, 2, 1, 3]); // [B, n_heads, N, d_heads]
        let v = v.permute([0, 2, 1, 3]); // [B, n_heads, N, d_heads]

        // Apply positional encoding
        let (q_tmp, k_tmp) = self.rope.apply(
            q.clone().slice(s![.., .., 5..]),
            k.clone().slice(s![.., .., 5..]),
            h.to_i64(),
            w.to_i64(),
        );
        let q = Tensor::cat(vec![q.slice(s![.., .., ..5]), q_tmp], 2);
        let k = Tensor::cat(vec![k.slice(s![.., .., ..5]), k_tmp], 2);

        // Compute attention
        let attention_v = attention(
            q,
            k,
            v,
            None,
            None,
            AttentionModuleOptions {
                scale: None,
                softcap: None,
                is_causal: false,
            },
        );

        let attention_v = attention_v.permute([0, 2, 1, 3]); // [B, N, n_heads, d_heads]
        let attention_v = attention_v.reshape([x_shape[0], x_shape[1], d_model]); // [B, N, d_model]
        let attention_v = self.proj.forward(attention_v);
        attention_v
    }
}

/// SelfAttentionBlock with LoRA-integrated Linear layers
#[derive(Module, Debug)]
pub struct SelfAttentionBlockLoRA<B: Backend> {
    norm1: LayerNorm<B>,
    attention: SelfAttentionLoRA<B>,
    layer_scale1: LayerScale<B>,
    norm2: LayerNorm<B>,
    ffn_layer: FFNLayerLoRA<B>,
    layer_scale2: LayerScale<B>,
}

#[derive(Config, Debug)]
pub struct SelfAttentionBlockLoRAConfig {
    d_model: usize,
    n_heads: usize,
    lora_config: LoRAConfig,
    qkv_bias: bool,
    /// FFN layer type for LoRA
    ffn_type: FFNType,
    /// FFN expansion ratio (hidden_features = d_model * ffn_ratio)
    ffn_ratio: usize,
    /// Alignment for SwiGLU hidden features
    align_to: usize,
}

/// Enum to specify FFN layer type
#[derive(Config, Debug)]
pub enum FFNType {
    MLP,
    SwiGLU,
}

impl SelfAttentionBlockLoRAConfig {
    pub fn create(
        d_model: usize,
        n_heads: usize,
        lora_config: LoRAConfig,
        qkv_bias: bool,
        ffn_type: FFNType,
        ffn_ratio: usize,
        align_to: usize,
    ) -> Self {
        Self {
            d_model,
            n_heads,
            lora_config,
            qkv_bias,
            ffn_type,
            ffn_ratio,
            align_to,
        }
    }

    pub fn init<B: Backend>(&self, rope: RoPE<B>, device: &B::Device) -> SelfAttentionBlockLoRA<B> {
        let ffn_layer = match &self.ffn_type {
            FFNType::MLP => {
                let hidden_features = self.d_model * self.ffn_ratio;
                FFNLayerLoRA::MLP(
                    MLPLoRAConfig {
                        in_features: self.d_model,
                        hidden_features,
                        out_features: self.d_model,
                        lora_config: self.lora_config.clone(),
                    }
                    .init(device),
                )
            }
            FFNType::SwiGLU => {
                let hidden_features = self.d_model * self.ffn_ratio;
                FFNLayerLoRA::SwiGLU(
                    SwiGLUFFNLoRAConfig {
                        in_features: self.d_model,
                        hidden_features,
                        out_features: self.d_model,
                        align_to: self.align_to,
                        lora_config: self.lora_config.clone(),
                    }
                    .init(device),
                )
            }
        };

        SelfAttentionBlockLoRA {
            norm1: LayerNormConfig::new(self.d_model)
                .with_epsilon(1e-5)
                .init(device)
                .no_grad(),
            attention: SelfAttentionLoRAConfig::create(
                self.d_model,
                self.n_heads,
                self.lora_config.clone(),
                self.qkv_bias,
            )
            .init(rope, device),
            layer_scale1: LayerScaleConfig::new(self.d_model).init(device).no_grad(),
            norm2: LayerNormConfig::new(self.d_model)
                .with_epsilon(1e-5)
                .init(device)
                .no_grad(),
            ffn_layer: ffn_layer,
            layer_scale2: LayerScaleConfig::new(self.d_model).init(device).no_grad(),
        }
    }
}

impl<B: Backend> SelfAttentionBlockLoRA<B> {
    pub fn forward(&self, x: Tensor<B, 3>, h: usize, w: usize) -> Tensor<B, 3> {
        // Attention with residual connection: x + layer_scale1 * attention(norm1(x))
        let x_attn = x.clone()
            + self
                .layer_scale1
                .forward(self.attention.forward(self.norm1.forward(x), h, w));
        // FFN with residual connection: x_attn + layer_scale2 * ffn(norm2(x_attn))
        x_attn.clone()
            + self
                .layer_scale2
                .forward(self.ffn_layer.forward(self.norm2.forward(x_attn)))
    }
}

/// DINOv3 with integrated LoRA adapters
#[derive(Module, Debug)]
pub struct DINOv3LoRA<B: Backend> {
    patch_embedding: Conv2d<B>,
    class_token: Param<Tensor<B, 3>>,
    register_tokens: Param<Tensor<B, 3>>,
    mask_token: Param<Tensor<B, 3>>,
    self_attention_blocks: Vec<SelfAttentionBlockLoRA<B>>,
    norm: LayerNorm<B>,
}

/// DINOv3 with LoRA output - uses the same type as regular DINOv3 for compatibility
pub type DINOv3LoRAOutput<B> = DINOv3Output<B>;

/// Helper function to get FFN type, ratio, and align_to from DINOv3 type
fn get_ffn_config(dinov3_type: &DINOv3Type) -> (FFNType, usize, usize) {
    match dinov3_type {
        DINOv3Type::DINOv3ViTS => (FFNType::MLP, 4, 8),
        DINOv3Type::DINOv3ViTSPlus => (FFNType::SwiGLU, 6, 8),
        DINOv3Type::DINOv3ViTB => (FFNType::MLP, 4, 8),
        DINOv3Type::DINOv3ViTL => (FFNType::MLP, 4, 8),
        DINOv3Type::DINOv3ViTHPlus => (FFNType::SwiGLU, 6, 8),
        DINOv3Type::DINOv3ViT7B => (FFNType::SwiGLU, 3, 64),
    }
}

impl DINOv3LoRAConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> DINOv3LoRA<B> {
        let dinov3_parameters = self.dinov3_type.get_parameters::<B>(device);

        let (ffn_type, ffn_ratio, align_to) = get_ffn_config(&self.dinov3_type);

        let rope =
            RoPEConfig::new((dinov3_parameters.d_model / dinov3_parameters.n_heads).to_i64())
                .init::<B>(device);
        let mut self_attention_blocks =
            Vec::<SelfAttentionBlockLoRA<B>>::with_capacity(dinov3_parameters.depth);
        for _ in 0..dinov3_parameters.depth {
            let block = SelfAttentionBlockLoRAConfig::create(
                dinov3_parameters.d_model,
                dinov3_parameters.n_heads,
                self.lora_config.clone(),
                dinov3_parameters.qkv_bias,
                ffn_type.clone(),
                ffn_ratio,
                align_to,
            )
            .init(rope.clone(), device);
            self_attention_blocks.push(block);
        }
        DINOv3LoRA {
            patch_embedding: Conv2dConfig::new(
                [3, dinov3_parameters.d_model],
                [self.patch_size, self.patch_size],
            )
            .with_stride([16, 16])
            .init(device)
            .no_grad(),
            class_token: Param::from_tensor(Tensor::<B, 3>::zeros(
                [1, 1, dinov3_parameters.d_model],
                device,
            ))
            .no_grad(),
            register_tokens: Param::from_tensor(Tensor::<B, 3>::zeros(
                [1, 4, dinov3_parameters.d_model],
                device,
            ))
            .no_grad(),
            mask_token: Param::from_tensor(Tensor::<B, 3>::zeros(
                [1, 1, dinov3_parameters.d_model],
                device,
            ))
            .no_grad(),
            self_attention_blocks: self_attention_blocks,
            norm: LayerNormConfig::new(dinov3_parameters.d_model)
                .with_epsilon(1e-5)
                .init(device)
                .no_grad(),
        }
    }
}

fn normalize<B: Backend>(tensor: Tensor<B, 4>) -> Tensor<B, 4> {
    let mean_tensor =
        Tensor::<B, 4>::from_data([[[[MEAN[0]]], [[MEAN[1]]], [[MEAN[2]]]]], &tensor.device())
            .reshape([1, 3, 1, 1]);
    let std_tensor =
        Tensor::<B, 4>::from_data([[[[STD[0]]], [[STD[1]]], [[STD[2]]]]], &tensor.device())
            .reshape([1, 3, 1, 1]);
    (tensor - mean_tensor) / std_tensor
}

impl<B: Backend> DINOv3LoRA<B> {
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

    /// Load base DINOv3 weights into the frozen base Linear layers of the LoRA modules
    pub fn load_weights(&mut self, file: &Path) -> Result<(), Box<dyn Error>> {
        println!("Loading DINOv3 weights into LoRA-enabled model...");

        // Use the existing DINOv3 weight loading but map to our LinearWithLoRA base layers
        let mut remapper = KeyRemapper::new()
            .add_pattern(r"^embeddings\.cls_token", r"class_token")?
            .add_pattern(r"^embeddings\.register_tokens", r"register_tokens")?
            .add_pattern(r"^embeddings\.mask_token", r"mask_token")?
            .add_pattern(r"^embeddings\.patch_embeddings", r"patch_embedding")?
            .add_pattern(
                r"^layer\.(\d+)\.attention\.q_proj\.",
                r"self_attention_blocks.$1.attention.q.base.",
            )?
            .add_pattern(
                r"^layer\.(\d+)\.attention\.k_proj\.",
                r"self_attention_blocks.$1.attention.k.base.",
            )?
            .add_pattern(
                r"^layer\.(\d+)\.attention\.v_proj\.",
                r"self_attention_blocks.$1.attention.v.base.",
            )?
            .add_pattern(
                r"^layer\.(\d+)\.attention\.o_proj\.",
                r"self_attention_blocks.$1.attention.proj.base.",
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
            FFNLayerLoRA::MLP(_) => {
                remapper = remapper
                    .add_pattern(
                        r"^layer\.(\d+)\.mlp\.up_proj\.",
                        r"self_attention_blocks.$1.ffn_layer.MLP.fc1.base.",
                    )?
                    .add_pattern(
                        r"^layer\.(\d+)\.mlp\.down_proj\.",
                        r"self_attention_blocks.$1.ffn_layer.MLP.fc2.base.",
                    )?;
            }
            FFNLayerLoRA::SwiGLU(_) => {
                remapper = remapper
                    .add_pattern(
                        r"^layer\.(\d+)\.mlp\.gate_proj\.",
                        r"self_attention_blocks.$1.ffn_layer.SwiGLU.w1.base.",
                    )?
                    .add_pattern(
                        r"^layer\.(\d+)\.mlp\.up_proj\.",
                        r"self_attention_blocks.$1.ffn_layer.SwiGLU.w2.base.",
                    )?
                    .add_pattern(
                        r"^layer\.(\d+)\.mlp\.down_proj\.",
                        r"self_attention_blocks.$1.ffn_layer.SwiGLU.w3.base.",
                    )?;
            }
        }

        let mut store: SafetensorsStore = SafetensorsStore::from_file(file)
            .with_from_adapter(PyTorchToBurnAdapter)
            .remap(remapper)
            .allow_partial(true);

        // Load weights, allowing missing keys (LoRA parameters won't be in source)
        let result = self.load_from(&mut store).unwrap();
        assert!(result.skipped.is_empty());
        assert!(result.unused.is_empty());

        println!("Base DINOv3 weights loaded successfully (LoRA adapters randomly initialized)");
        Ok(())
    }

    pub fn inference(&self, image_file: &Path, device: &B::Device) -> DINOv3Output<B> {
        let image = ImageReader::open(image_file)
            .unwrap()
            .with_guessed_format()
            .unwrap()
            .decode()
            .unwrap();
        let tensor = rgb_image_to_tensor(image, device);
        let tensor = tensor.unsqueeze::<4>(); // [1, 3, H, W]
        let output = self.forward(tensor);
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::{Autodiff, LibTorch};

    type Backend = Autodiff<LibTorch>;

    #[test]
    fn test_dino_v3_lora_freeze_base_parameters() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;

        let lora_config = LoRAConfig {
            in_features: 384,
            out_features: 384,
            rank: 8,
            alpha_ratio: 2.0,
            dropout: 0.0,
        };

        let dinov3_lora_config = DINOv3LoRAConfig {
            dinov3_type: DINOv3Type::DINOv3ViTSPlus,
            patch_size: 16,
            lora_config,
        };

        let dinov3_lora: DINOv3LoRA<Backend> = dinov3_lora_config.init(&device);

        // Test that non-LoRA parameters are indeed frozen (require_grad = false)

        // Check patch_embedding
        assert!(
            !dinov3_lora.patch_embedding.weight.val().is_require_grad(),
            "patch_embedding.weight should not require grad"
        );
        if let Some(bias) = &dinov3_lora.patch_embedding.bias {
            assert!(
                !bias.val().is_require_grad(),
                "patch_embedding.bias should not require grad"
            );
        }

        // Check tokens
        assert!(
            !dinov3_lora.class_token.val().is_require_grad(),
            "class_token should not require grad"
        );
        assert!(
            !dinov3_lora.register_tokens.val().is_require_grad(),
            "register_tokens should not require grad"
        );
        assert!(
            !dinov3_lora.mask_token.val().is_require_grad(),
            "mask_token should not require grad"
        );

        // Check norm
        assert!(
            !dinov3_lora.norm.gamma.val().is_require_grad(),
            "norm.gamma should not require grad"
        );
        if let Some(beta) = &dinov3_lora.norm.beta {
            assert!(
                !beta.val().is_require_grad(),
                "norm.beta should not require grad"
            );
        }

        // Check that attention layers have frozen base weights
        for (i, block) in dinov3_lora.self_attention_blocks.iter().enumerate() {
            // Check that the base linear layers in attention are frozen
            assert!(
                !block.attention.q.base.weight.val().is_require_grad(),
                "Block {} Q base weight should not require grad",
                i
            );
            assert!(
                !block.attention.k.base.weight.val().is_require_grad(),
                "Block {} K base weight should not require grad",
                i
            );
            assert!(
                !block.attention.v.base.weight.val().is_require_grad(),
                "Block {} V base weight should not require grad",
                i
            );
            assert!(
                !block.attention.proj.base.weight.val().is_require_grad(),
                "Block {} proj base weight should not require grad",
                i
            );

            // But LoRA parameters should require grad
            assert!(
                block.attention.q.lora.lora_a.val().is_require_grad(),
                "Block {} Q LoRA A should require grad",
                i
            );
            assert!(
                block.attention.q.lora.lora_b.val().is_require_grad(),
                "Block {} Q LoRA B should require grad",
                i
            );
            assert!(
                block.attention.k.lora.lora_a.val().is_require_grad(),
                "Block {} K LoRA A should require grad",
                i
            );
            assert!(
                block.attention.k.lora.lora_b.val().is_require_grad(),
                "Block {} K LoRA B should require grad",
                i
            );

            // Check that norm layers are frozen
            assert!(
                !block.norm1.gamma.val().is_require_grad(),
                "Block {} norm1.gamma should not require grad",
                i
            );
            if let Some(beta) = &block.norm1.beta {
                assert!(
                    !beta.val().is_require_grad(),
                    "Block {} norm1.beta should not require grad",
                    i
                );
            }
            assert!(
                !block.norm2.gamma.val().is_require_grad(),
                "Block {} norm2.gamma should not require grad",
                i
            );
            if let Some(beta) = &block.norm2.beta {
                assert!(
                    !beta.val().is_require_grad(),
                    "Block {} norm2.beta should not require grad",
                    i
                );
            }

            // Check that layer scales are frozen
            assert!(
                !block.layer_scale1.gamma.val().is_require_grad(),
                "Block {} layer_scale1.gamma should not require grad",
                i
            );
            assert!(
                !block.layer_scale2.gamma.val().is_require_grad(),
                "Block {} layer_scale2.gamma should not require grad",
                i
            );

            // Check that FFN layers have frozen base weights but trainable LoRA params
            match &block.ffn_layer {
                FFNLayerLoRA::MLP(mlp) => {
                    assert!(
                        !mlp.fc1.base.weight.val().is_require_grad(),
                        "Block {} MLP fc1 base should not require grad",
                        i
                    );
                    assert!(
                        !mlp.fc2.base.weight.val().is_require_grad(),
                        "Block {} MLP fc2 base should not require grad",
                        i
                    );
                    // LoRA params should require grad
                    assert!(
                        mlp.fc1.lora.lora_a.val().is_require_grad(),
                        "Block {} MLP fc1 LoRA A should require grad",
                        i
                    );
                    assert!(
                        mlp.fc1.lora.lora_b.val().is_require_grad(),
                        "Block {} MLP fc1 LoRA B should require grad",
                        i
                    );
                }
                FFNLayerLoRA::SwiGLU(swiglu) => {
                    assert!(
                        !swiglu.w1.base.weight.val().is_require_grad(),
                        "Block {} SwiGLU w1 base should not require grad",
                        i
                    );
                    assert!(
                        !swiglu.w2.base.weight.val().is_require_grad(),
                        "Block {} SwiGLU w2 base should not require grad",
                        i
                    );
                    assert!(
                        !swiglu.w3.base.weight.val().is_require_grad(),
                        "Block {} SwiGLU w3 base should not require grad",
                        i
                    );
                    // LoRA params should require grad
                    assert!(
                        swiglu.w1.lora.lora_a.val().is_require_grad(),
                        "Block {} SwiGLU w1 LoRA A should require grad",
                        i
                    );
                    assert!(
                        swiglu.w1.lora.lora_b.val().is_require_grad(),
                        "Block {} SwiGLU w1 LoRA B should require grad",
                        i
                    );
                }
            }
        }

        println!("All non-LoRA parameters are correctly frozen and LoRA parameters are trainable!");
    }

    #[test]
    fn test_dino_v3_lora_forward() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;

        let lora_config = LoRAConfig {
            in_features: 384,
            out_features: 384,
            rank: 8,
            alpha_ratio: 2.0,
            dropout: 0.0,
        };

        let dinov3_lora_config = DINOv3LoRAConfig {
            dinov3_type: DINOv3Type::DINOv3ViTSPlus,
            patch_size: 16,
            lora_config,
        };

        let dinov3_lora: DINOv3LoRA<Backend> = dinov3_lora_config.init(&device);

        // Test forward pass
        let x = Tensor::<Backend, 4>::random(
            [2, 3, 224, 224],
            burn::tensor::Distribution::Uniform(0., 1.),
            &device,
        );
        let output = dinov3_lora.forward(x);

        assert!(
            output.class_token.shape() == Shape::new([2, 1, 384])
                && output.register_tokens.shape() == Shape::new([2, 4, 384])
                && output.patch_tokens.shape() == Shape::new([2, 14, 14, 384])
        );

        println!("DINOv3LoRA forward pass works correctly!");
    }

    #[test]
    fn test_load_dinov3_vitsplus_weights_lora() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;

        let lora_config = LoRAConfig {
            in_features: 384,
            out_features: 384,
            rank: 8,
            alpha_ratio: 2.0,
            dropout: 0.0,
        };

        let dinov3_lora_config = DINOv3LoRAConfig {
            dinov3_type: DINOv3Type::DINOv3ViTSPlus,
            patch_size: 16,
            lora_config,
        };

        let mut dinov3_lora: DINOv3LoRA<Backend> = dinov3_lora_config.init(&device);

        let weight_path = Path::new("src/weights/DINOv3-ViTSPlus/model.safetensors");

        // Test that weights can be loaded without error
        let result = dinov3_lora.load_weights(weight_path);
        assert!(
            result.is_ok(),
            "Failed to load DINOv3ViTSPlus weights into LoRA model: {:?}",
            result
        );

        // Test that after loading weights, forward pass still works
        let x = Tensor::<Backend, 4>::random(
            [1, 3, 224, 224],
            burn::tensor::Distribution::Uniform(0., 1.),
            &device,
        );
        let output = dinov3_lora.forward(x);
        assert!(
            output.class_token.shape() == Shape::new([1, 1, 384])
                && output.register_tokens.shape() == Shape::new([1, 4, 384])
                && output.patch_tokens.shape() == Shape::new([1, 14, 14, 384])
        );

        // Verify that base parameters are still frozen after loading weights
        for (i, block) in dinov3_lora.self_attention_blocks.iter().enumerate() {
            assert!(
                !block.attention.q.base.weight.val().is_require_grad(),
                "Block {} Q base weight should remain frozen after loading weights",
                i
            );
            assert!(
                block.attention.q.lora.lora_a.val().is_require_grad(),
                "Block {} Q LoRA A should remain trainable after loading weights",
                i
            );
        }
    }
}
