//! Self-attention blocks and feed-forward networks for DINOv3.
//!
//! Contains the self-attention block (Q/K/V projection, RoPE, scaled
//! dot-product attention, output projection, and LayerScale), plus the
//! MLP and SwiGLU feed-forward variants used by the different ViT sizes.

use std::fmt::Debug;

use burn::{
    config::Config,
    module::Param,
    nn::{Gelu, LayerNorm, LayerNormConfig, Linear, LinearConfig},
    prelude::*,
    tensor::{activation::silu, backend::Backend, module::attention, ops::AttentionModuleOptions},
};

use crate::models::modules::rope::RoPE;

#[derive(Config, Debug)]
pub(crate) struct SelfAttentionBlockConfig {
    d_model: usize,
    n_heads: usize,
}

impl SelfAttentionBlockConfig {
    pub(crate) fn init<B: Backend>(
        &self,
        rope: RoPE<B>,
        ffn_layer: FFNLayer<B>,
        qkv_bias: bool,
        device: &B::Device,
    ) -> SelfAttentionBlock<B> {
        SelfAttentionBlock {
            norm1: LayerNormConfig::new(self.d_model)
                .with_epsilon(1e-5)
                .init(device),
            attention: SelfAttentionConfig::new(self.d_model, self.n_heads)
                .init(rope, qkv_bias, device),
            layer_scale1: LayerScaleConfig::new(self.d_model).init(device),
            norm2: LayerNormConfig::new(self.d_model)
                .with_epsilon(1e-5)
                .init(device),
            ffn_layer: ffn_layer,
            layer_scale2: LayerScaleConfig::new(self.d_model).init(device),
        }
    }
}

/// One transformer block: pre-norm attention + FFN, each with a LayerScale residual.
#[derive(Module, Debug)]
pub struct SelfAttentionBlock<B: Backend> {
    norm1: LayerNorm<B>,
    pub attention: SelfAttention<B>,
    layer_scale1: LayerScale<B>,
    norm2: LayerNorm<B>,
    pub ffn_layer: FFNLayer<B>,
    layer_scale2: LayerScale<B>,
}

impl<B: Backend> SelfAttentionBlock<B> {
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

#[derive(Config, Debug)]
pub(crate) struct SelfAttentionConfig {
    d_model: usize,
    n_heads: usize,
}

impl SelfAttentionConfig {
    pub(crate) fn init<B: Backend>(
        &self,
        rope: RoPE<B>,
        qkv_bias: bool,
        device: &B::Device,
    ) -> SelfAttention<B> {
        SelfAttention {
            n_heads: self.n_heads,
            q: LinearConfig::new(self.d_model, self.d_model)
                .with_bias(qkv_bias)
                .init(device),
            k: LinearConfig::new(self.d_model, self.d_model)
                .with_bias(false)
                .init(device),
            v: LinearConfig::new(self.d_model, self.d_model)
                .with_bias(qkv_bias)
                .init(device),
            rope: rope,
            proj: LinearConfig::new(self.d_model, self.d_model).init(device),
        }
    }
}

/// Multi-head self-attention with 2D RoPE applied to the patch tokens.
#[derive(Module, Debug)]
pub struct SelfAttention<B: Backend> {
    n_heads: usize,
    pub q: Linear<B>,
    pub k: Linear<B>,
    pub v: Linear<B>,
    pub rope: RoPE<B>,
    pub proj: Linear<B>,
}

impl<B: Backend> SelfAttention<B> {
    pub fn forward(&self, x: Tensor<B, 3>, h: usize, w: usize) -> Tensor<B, 3> {
        let x_shape = x.shape();
        let d_model = self.q.weight.shape()[0];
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
        let (q_tmp, k_tmp) = self.rope.apply(
            q.clone().slice(s![.., .., 5..]),
            k.clone().slice(s![.., .., 5..]),
            h.to_i64(),
            w.to_i64(),
        );
        let q = Tensor::cat(vec![q.slice(s![.., .., ..5]), q_tmp], 2);
        let k = Tensor::cat(vec![k.slice(s![.., .., ..5]), k_tmp], 2);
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

/// Configuration for a LayerScale parameter.
#[derive(Config, Debug)]
pub struct LayerScaleConfig {
    d_model: usize,
    #[config[default=1e-5]]
    scale: f32,
}

impl LayerScaleConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> LayerScale<B> {
        let gamma = Tensor::ones(Shape::new([self.d_model]), device).mul_scalar(self.scale);
        LayerScale {
            gamma: Param::from_tensor(gamma),
        }
    }
}

/// Per-channel learnable scale used in the residual paths of the transformer block.
#[derive(Module, Debug)]
pub struct LayerScale<B: Backend> {
    pub gamma: Param<Tensor<B, 1>>,
}

impl<B: Backend> LayerScale<B> {
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        x.mul(self.gamma.val().unsqueeze::<3>())
    }
}

/// Feed-forward network variant: SwiGLU or standard MLP.
#[derive(Module, Debug)]
pub enum FFNLayer<B: Backend> {
    SwiGLU(SwiGLUFFN<B>),
    MLP(MLP<B>),
}

impl<B: Backend> From<SwiGLUFFN<B>> for FFNLayer<B> {
    fn from(ffn: SwiGLUFFN<B>) -> Self {
        Self::SwiGLU(ffn)
    }
}

impl<B: Backend> From<MLP<B>> for FFNLayer<B> {
    fn from(ffn: MLP<B>) -> Self {
        Self::MLP(ffn)
    }
}

impl<B: Backend> FFNLayer<B> {
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        match self {
            FFNLayer::SwiGLU(ffn) => ffn.forward(x),
            FFNLayer::MLP(ffn) => ffn.forward(x),
        }
    }
}

#[derive(Config, Debug)]
pub(crate) struct MLPConfig {
    in_features: usize,
    hidden_features: usize,
    out_features: usize,
}

impl MLPConfig {
    pub(crate) fn init<B: Backend>(&self, device: &B::Device) -> MLP<B> {
        MLP {
            fc1: LinearConfig::new(self.in_features, self.hidden_features).init(device),
            act: Gelu::new(),
            fc2: LinearConfig::new(self.hidden_features, self.out_features).init(device),
        }
    }
}

/// Standard MLP feed-forward network (GELU activation).
#[derive(Module, Debug)]
pub struct MLP<B: Backend> {
    fc1: Linear<B>,
    act: Gelu,
    fc2: Linear<B>,
}

impl<B: Backend> MLP<B> {
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        self.fc2.forward(self.act.forward(self.fc1.forward(x)))
    }
}

#[derive(Config, Debug)]
pub(crate) struct SwiGLUFFNConfig {
    in_features: usize,
    hidden_features: usize,
    out_features: usize,
    align_to: usize,
}

impl SwiGLUFFNConfig {
    pub(crate) fn init<B: Backend>(&self, device: &B::Device) -> SwiGLUFFN<B> {
        let d = self.hidden_features.to_i32() * 2 / 3;
        let hidden_features = (d + (-d % self.align_to.to_i32())).to_usize();
        SwiGLUFFN {
            w1: LinearConfig::new(self.in_features, hidden_features).init(device),
            w2: LinearConfig::new(self.in_features, hidden_features).init(device),
            w3: LinearConfig::new(hidden_features, self.out_features).init(device),
        }
    }
}

/// SwiGLU feed-forward network used by the larger DINOv3 variants.
#[derive(Module, Debug)]
pub struct SwiGLUFFN<B: Backend> {
    w1: Linear<B>,
    w2: Linear<B>,
    w3: Linear<B>,
}

impl<B: Backend> SwiGLUFFN<B> {
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let x1 = self.w1.forward(x.clone());
        let x2 = self.w2.forward(x);
        let hidden = silu(x1).mul(x2);
        self.w3.forward(hidden)
    }
}
