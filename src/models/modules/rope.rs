//! Rotary Positional Embedding (RoPE) for 2D patch grids.
//!
//! Applies rotary embeddings to query and key tensors using a 2D coordinate
//! grid (height x width), following the DINOv3 convention.

use std::{f32::consts::PI, ops::Range};

use burn::{
    config::Config,
    prelude::*,
    tensor::{
        backend::Backend,
        grid::{GridIndexing, GridOptions, GridSparsity, meshgrid},
    },
};

/// Configuration for the rotary positional embedding.
#[derive(Config, Debug)]
pub struct RoPEConfig {
    d_head: i64,
    #[config[default = 100.]]
    base: f32,
}

impl RoPEConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> RoPE<B> {
        RoPE {
            periods: Tensor::from_data([self.base], device).powf(
                Tensor::arange(
                    std::ops::Range {
                        start: 0,
                        end: self.d_head / 4,
                    },
                    device,
                )
                .float()
                .mul_scalar(2)
                .div_scalar(self.d_head / 2),
            ),
        }
    }
}

/// Rotary positional embedding module applying 2D RoPE to queries and keys.
#[derive(Module, Debug)]
pub struct RoPE<B: Backend> {
    periods: Tensor<B, 1>,
}

impl<B: Backend> RoPE<B> {
    // x is of shape [batch_size, n_heads, seq_without_class_and_register_tokens, d_head]
    pub fn apply(
        &self,
        q: Tensor<B, 4>,
        k: Tensor<B, 4>,
        h: i64,
        w: i64,
    ) -> (Tensor<B, 4>, Tensor<B, 4>) {
        let device = &q.device();
        let coords_h = Tensor::arange(Range { start: 0, end: h }, device)
            .float()
            .add_scalar(0.5) // Center coordinates
            .div_scalar(h);
        let coords_w = Tensor::arange(Range { start: 0, end: w }, device)
            .float()
            .add_scalar(0.5) // Center coordinates
            .div_scalar(w);
        let coords: [Tensor<B, 2>; 2] = meshgrid(
            &[coords_h, coords_w],
            GridOptions::new(GridIndexing::Matrix, GridSparsity::Dense),
        );
        let coords: Tensor<B, 3> = Tensor::stack(coords.to_vec(), 2);
        let coords: Tensor<B, 2> = Tensor::flatten(coords, 0, 1);
        let coords: Tensor<B, 2> = coords.mul_scalar(2.).sub_scalar(1.);
        let angles: Tensor<B, 3> = coords
            .unsqueeze_dim(2)
            .mul_scalar(PI)
            .mul_scalar(2)
            .div(self.periods.clone().unsqueeze::<3>());
        let angles: Tensor<B, 2> = angles.flatten(1, 2);
        let angles: Tensor<B, 2> = angles.repeat_dim(1, 2);
        let cos = angles.clone().cos();
        let sin = angles.clone().sin();
        let q = self.add_sin_cos(q, sin.clone(), cos.clone());
        let k = self.add_sin_cos(k, sin.clone(), cos.clone());
        (q, k)
    }

    fn add_sin_cos(&self, x: Tensor<B, 4>, sin: Tensor<B, 2>, cos: Tensor<B, 2>) -> Tensor<B, 4> {
        let chunks = x.clone().chunk(2, 3);
        let rotated = Tensor::cat(vec![chunks[1].clone().mul_scalar(-1), chunks[0].clone()], 3);
        x.mul(cos.unsqueeze::<4>())
            .add(rotated.mul(sin.unsqueeze::<4>()))
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use burn::backend::LibTorch;

    type Backend = LibTorch;

    #[test]
    fn test_rope() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let x = Tensor::<Backend, 4>::ones([8, 14, 14, 384], &device);
        let rope: RoPE<Backend> = RoPEConfig::new(64).init(&device);
        let q = x.clone().reshape([8, 6, 14 * 14, 64]);
        let k = x.clone().reshape([8, 6, 14 * 14, 64]);
        let (q, k): (Tensor<Backend, 4>, Tensor<Backend, 4>) = rope.apply(q, k, 14, 14);
        assert!(
            q.shape() == Shape::new([8, 6, 14 * 14, 64])
                && k.shape() == Shape::new([8, 6, 14 * 14, 64])
        );
    }
}
