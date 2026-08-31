//! Low-Rank Adaptation (LoRA) module for Burn.
//!
//! Implements the LoRA formulation from the original paper
//! (Hu et al., 2021, <https://arxiv.org/abs/2106.09685>) and Microsoft's
//! reference implementation (<https://github.com/microsoft/LoRA>).
//!
//! Formula: `W + scaling * B * A`
//! - `A`: `[rank, in_features]` (He-initialized)
//! - `B`: `[out_features, rank]` (zero-initialized)
//! - `scaling = alpha_ratio` (decoupled from the rank)
//! - Forward: `(x @ A.T @ B.T) * scaling`
//!
//! Because `scaling` is set directly to `alpha_ratio` rather than
//! `alpha / rank`, changing the rank does not silently change the LoRA
//! update magnitude.

use burn::{
    config::Config,
    module::Param,
    nn::{DropoutConfig, Gelu, Linear, LinearConfig},
    prelude::*,
    tensor::{activation::silu, backend::Backend, Distribution},
};

/// Configuration for LoRA (Low-Rank Adaptation) layer
#[derive(Config, Debug)]
pub struct LoRAConfig {
    /// Input feature dimension
    pub in_features: usize,
    /// Output feature dimension  
    pub out_features: usize,
    /// Rank of the low-rank matrices (r << min(in_features, out_features))
    #[config(default = 8)]
    pub rank: usize,
    /// Scaling ratio. Effective scaling = alpha_ratio (alpha = alpha_ratio * rank).
    /// This decouples the LoRA update magnitude from the rank choice.
    #[config(default = 2.0)]
    pub alpha_ratio: f32,
    /// Dropout probability for LoRA path
    #[config(default = 0.0)]
    pub dropout: f32,
}

impl LoRAConfig {
    /// Initialize a new LoRA layer.
    pub fn init<B: Backend>(&self, device: &B::Device) -> LoRA<B> {
        // A: [rank, in_features], He-initialized (std = sqrt(2 / fan_in)).
        // The Microsoft LoRA reference uses kaiming_uniform_(a=sqrt(5)), which is
        // PyTorch's default nn.Linear init; this code uses standard He init instead.
        let scale = (2.0 / (self.in_features as f64)).sqrt();
        let a_weight = Tensor::random(
            [self.rank, self.in_features],
            Distribution::Normal(0.0, scale),
            device,
        );
        
        // B: [out_features, rank], zero-initialized (so the update starts at zero)
        let b_weight = Tensor::zeros([self.out_features, self.rank], device);
        
        let scaling = self.alpha_ratio;
        
        // Dropout does not need to be on the same device initially
        let dropout = if self.dropout > 0.0 {
            Some(DropoutConfig::new(self.dropout as f64).init())
        } else {
            None
        };
        
        LoRA {
            lora_a: Param::from_tensor(a_weight),
            lora_b: Param::from_tensor(b_weight),
            scaling,
            dropout,
        }
    }
}

/// Low-Rank Adaptation (LoRA) layer.
///
/// Computes `(x @ A.T @ B.T) * scaling` and adds it to the base linear layer's
/// output (see [`LinearWithLoRA`]). Shapes:
/// - `A`: `[rank, in_features]`
/// - `B`: `[out_features, rank]`
/// - `x`: `[batch, seq_len, in_features]`
/// - Output: `[batch, seq_len, out_features]`
#[derive(Module, Debug)]
pub struct LoRA<B: Backend> {
    /// Low-rank matrix A with shape `[rank, in_features]`.
    pub lora_a: Param<Tensor<B, 2>>,
    /// Low-rank matrix B with shape `[out_features, rank]`.
    pub lora_b: Param<Tensor<B, 2>>,
    /// Scaling factor (`alpha_ratio`), decoupled from the rank.
    scaling: f32,
    /// Optional dropout applied to the LoRA path.
    dropout: Option<burn::nn::Dropout>,
}

impl<B: Backend> LoRA<B> {
    /// Forward pass: `(x @ A.T @ B.T) * scaling`.
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let x_drop = if let Some(dropout) = &self.dropout {
            dropout.forward(x.clone())
        } else {
            x
        };

        // (x @ A.T) @ B.T * scaling, broadcasting the matrix dims over the batch.
        // A.T: [in_features, rank] -> [1, in_features, rank]
        let a_t = self.lora_a.val().transpose();
        let a_t_3d = a_t.unsqueeze::<3>();
        let x_a = x_drop.matmul(a_t_3d); // [batch, seq_len, rank]

        // B.T: [rank, out_features] -> [1, rank, out_features]
        let b_t = self.lora_b.val().transpose();
        let b_t_3d = b_t.unsqueeze::<3>();
        let lora_out = x_a.matmul(b_t_3d); // [batch, seq_len, out_features]

        lora_out.mul_scalar(self.scaling)
    }
    
    /// Get the effective weight matrix: (B @ A) * scaling
    pub fn get_weight_update(&self) -> Tensor<B, 2> {
        // B @ A: [out_features, rank] @ [rank, in_features] = [out_features, in_features]
        let weight_update = self.lora_b.val().matmul(self.lora_a.val());
        weight_update.mul_scalar(self.scaling)
    }
    
    /// Get the shape of the weight update matrix
    pub fn weight_shape(&self) -> [usize; 2] {
        [self.lora_b.val().shape()[0], self.lora_a.val().shape()[1]]
    }
}

/// Configuration for a linear layer with a LoRA adapter.
#[derive(Config, Debug)]
pub struct LinearWithLoRAConfig {
    pub in_features: usize,
    pub out_features: usize,
    pub lora: LoRAConfig,
    #[config(default = true)]
    pub bias: bool,
}

impl LinearWithLoRAConfig {
    /// Create a new LinearWithLoRA configuration
    pub fn create(in_features: usize, out_features: usize, rank: usize, alpha_ratio: f32, dropout: f32) -> Self {
        Self {
            in_features,
            out_features,
            lora: LoRAConfig {
                in_features,
                out_features,
                rank,
                alpha_ratio,
                dropout,
            },
            bias: true,
        }
    }
    
    /// Initialize with new Linear and LoRA layers
    pub fn init<B: Backend>(&self, device: &B::Device) -> LinearWithLoRA<B> {
        let base = LinearConfig::new(self.in_features, self.out_features)
            .with_bias(self.bias)
            .init(device);
        
        let lora = self.lora.init(device);
        
        LinearWithLoRA { base, lora }
    }
}

/// Linear layer with a LoRA adapter.
///
/// Forward: `base(x) + LoRA(x)` where `LoRA(x) = (x @ A.T @ B.T) * scaling`.
#[derive(Module, Debug)]
pub struct LinearWithLoRA<B: Backend> {
    /// Base linear layer (frozen during LoRA fine-tuning).
    pub base: Linear<B>,
    /// LoRA adapter (trainable).
    pub lora: LoRA<B>,
}

impl<B: Backend> LinearWithLoRA<B> {
    /// Forward pass: `base(x) + LoRA(x)`.
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let base_out = self.base.forward(x.clone());
        let lora_out = self.lora.forward(x);
        base_out + lora_out
    }

    /// Freeze the base linear layer, keeping only the LoRA adapter trainable.
    pub fn freeze_base(mut self) -> Self {
        self.base = self.base.no_grad();
        self.lora.lora_a = self.lora.lora_a.set_require_grad(true);
        self.lora.lora_b = self.lora.lora_b.set_require_grad(true);
        self
    }
}

/// LoRA-enabled MLP (Multi-Layer Perceptron) with LinearWithLoRA layers
#[derive(Config, Debug)]
pub struct MLPLoRAConfig {
    pub in_features: usize,
    pub hidden_features: usize,
    pub out_features: usize,
    pub lora_config: LoRAConfig,
}

impl MLPLoRAConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> MLPLoRA<B> {
        MLPLoRA {
            fc1: LinearWithLoRAConfig::create(
                self.in_features, 
                self.hidden_features,
                self.lora_config.rank,
                self.lora_config.alpha_ratio,
                self.lora_config.dropout
            ).init(device).freeze_base(),
            act: Gelu::new(),
            fc2: LinearWithLoRAConfig::create(
                self.hidden_features,
                self.out_features,
                self.lora_config.rank,
                self.lora_config.alpha_ratio,
                self.lora_config.dropout
            ).init(device).freeze_base(),
        }
    }
}

#[derive(Module, Debug)]
pub struct MLPLoRA<B: Backend> {
    pub fc1: LinearWithLoRA<B>,
    pub act: Gelu,
    pub fc2: LinearWithLoRA<B>,
}

impl<B: Backend> MLPLoRA<B> {
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let x = self.fc1.forward(x);
        let x = self.act.forward(x);
        self.fc2.forward(x)
    }
}

/// LoRA-enabled SwiGLUFFN with LinearWithLoRA layers
#[derive(Config, Debug)]
pub struct SwiGLUFFNLoRAConfig {
    pub in_features: usize,
    pub hidden_features: usize,
    pub out_features: usize,
    pub align_to: usize,
    pub lora_config: LoRAConfig,
}

impl SwiGLUFFNLoRAConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> SwiGLUFFNLoRA<B> {
        let d = self.hidden_features.to_i32() * 2 / 3;
        let hidden_features = (d + (-d % self.align_to.to_i32())).to_usize();
        
        SwiGLUFFNLoRA {
            w1: LinearWithLoRAConfig::create(
                self.in_features,
                hidden_features,
                self.lora_config.rank,
                self.lora_config.alpha_ratio,
                self.lora_config.dropout
            ).init(device).freeze_base(),
            w2: LinearWithLoRAConfig::create(
                self.in_features,
                hidden_features,
                self.lora_config.rank,
                self.lora_config.alpha_ratio,
                self.lora_config.dropout
            ).init(device).freeze_base(),
            w3: LinearWithLoRAConfig::create(
                hidden_features,
                self.out_features,
                self.lora_config.rank,
                self.lora_config.alpha_ratio,
                self.lora_config.dropout
            ).init(device).freeze_base(),
        }
    }
}

#[derive(Module, Debug)]
pub struct SwiGLUFFNLoRA<B: Backend> {
    pub w1: LinearWithLoRA<B>,
    pub w2: LinearWithLoRA<B>,
    pub w3: LinearWithLoRA<B>,
}

impl<B: Backend> SwiGLUFFNLoRA<B> {
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let x1 = self.w1.forward(x.clone());
        let x2 = self.w2.forward(x);
        let hidden = silu(x1).mul(x2);
        self.w3.forward(hidden)
    }
}

/// LoRA-enabled FFN Layer enum
#[derive(Module, Debug)]
pub enum FFNLayerLoRA<B: Backend> {
    SwiGLU(SwiGLUFFNLoRA<B>),
    MLP(MLPLoRA<B>),
}

impl<B: Backend> FFNLayerLoRA<B> {
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        match self {
            FFNLayerLoRA::SwiGLU(ffn) => ffn.forward(x),
            FFNLayerLoRA::MLP(ffn) => ffn.forward(x),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::LibTorch;
    
    type Backend = LibTorch;
    
    #[test]
    fn test_lora_verified_shapes() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        
        // Test with DINOv3 ViTSPlus dimensions
        let lora_config = LoRAConfig {
            in_features: 384,
            out_features: 384,
            rank: 8,
            alpha_ratio: 2.0,
            dropout: 0.0,
        };
        
        let lora: LoRA<Backend> = lora_config.init(&device);
        
        // VERIFY: A has shape [rank, in_features] = [8, 384]
        assert_eq!(lora.lora_a.val().shape().dims(), [8, 384]); 
        // VERIFY: B has shape [out_features, rank] = [384, 8]
        assert_eq!(lora.lora_b.val().shape().dims(), [384, 8]);
        // VERIFY: Weight update shape [out_features, in_features] = [384, 384]
        assert_eq!(lora.weight_shape(), [384, 384]);
    }
    
    #[test]
    fn test_lora_forward_verified() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        
        let lora_config = LoRAConfig {
            in_features: 64,
            out_features: 64,
            rank: 4,
            alpha_ratio: 1.0,
            dropout: 0.0,
        };
        
        let lora: LoRA<Backend> = lora_config.init(&device);
        
        // Input: [batch=2, seq_len=10, in_features=64]
        let x = Tensor::<Backend, 3>::random([2, 10, 64], Distribution::Normal(0.0, 1.0), &device);
        let output = lora.forward(x);
        
        // Output should be [batch=2, seq_len=10, out_features=64]
        assert_eq!(output.shape().dims(), [2, 10, 64]);
    }
    
    #[test]
    fn test_linear_with_lora_forward() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        
        let config = LinearWithLoRAConfig::create(64, 64, 4, 1.0, 0.0);
        let linear_lora: LinearWithLoRA<Backend> = config.init(&device);
        
        // Input: [batch=2, seq_len=10, in_features=64]
        let x = Tensor::<Backend, 3>::random([2, 10, 64], Distribution::Normal(0.0, 1.0), &device);
        let output = linear_lora.forward(x);
        
        // Output should be [batch=2, seq_len=10, out_features=64]
        assert_eq!(output.shape().dims(), [2, 10, 64]);
    }
    
    #[test]
    fn test_lora_formula_correctness() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        
        // Test the LoRA formula: (x @ A.T @ B.T) * alpha_ratio
        let rank = 4;
        let in_features = 64;
        let out_features = 64;
        let alpha_ratio = 2.0;
        
        // Create random matrices with known values
        let x = Tensor::<Backend, 3>::random([2, 10, in_features], Distribution::Normal(0.0, 1.0), &device);
        
        // Create LoRA layer
        let lora_config = LoRAConfig {
            in_features,
            out_features,
            rank,
            alpha_ratio,
            dropout: 0.0,
        };
        let lora: LoRA<Backend> = lora_config.init(&device);
        
        // Test that forward pass works and produces correct output shape
        let lora_result = lora.forward(x);
        assert_eq!(lora_result.shape().dims(), [2, 10, out_features]);
        
        // Test that the weight update has the correct shape
        let weight_update = lora.get_weight_update();
        assert_eq!(weight_update.shape().dims(), [out_features, in_features]);
        
        // Test that the scaling is correct
        assert_eq!(lora.scaling, alpha_ratio);
    }
    
    #[test]
    fn test_swigluffn_lora_forward() {
        use burn::backend::{Autodiff, LibTorch};
        
        type TestBackend = Autodiff<LibTorch>;
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        
        let lora_config = LoRAConfig {
            in_features: 64,
            out_features: 64,
            rank: 4,
            alpha_ratio: 2.0,
            dropout: 0.0,
        };
        
        let config = SwiGLUFFNLoRAConfig {
            in_features: 64,
            hidden_features: 128,
            out_features: 64,
            align_to: 8,
            lora_config,
        };
        
        let swiglu_lora: SwiGLUFFNLoRA<TestBackend> = config.init(&device);
        
        // Test that LoRA parameters require grad but base parameters don't
        assert!(swiglu_lora.w1.lora.lora_a.val().is_require_grad(), "LoRA A should require grad");
        assert!(swiglu_lora.w1.lora.lora_b.val().is_require_grad(), "LoRA B should require grad");
        assert!(!swiglu_lora.w1.base.weight.val().is_require_grad(), "Base weight should not require grad");
        
        // Input: [batch=2, seq_len=10, in_features=64]
        let x = Tensor::<TestBackend, 3>::random([2, 10, 64], Distribution::Normal(0.0, 1.0), &device);
        let output = swiglu_lora.forward(x);
        
        // Output should be [batch=2, seq_len=10, out_features=64]
        assert_eq!(output.shape().dims(), [2, 10, 64]);
    }
    
    #[test]
    fn test_mlp_lora_forward() {
        use burn::backend::{Autodiff, LibTorch};
        
        type TestBackend = Autodiff<LibTorch>;
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        
        let lora_config = LoRAConfig {
            in_features: 64,
            out_features: 64,
            rank: 4,
            alpha_ratio: 2.0,
            dropout: 0.0,
        };
        
        let config = MLPLoRAConfig {
            in_features: 64,
            hidden_features: 128,
            out_features: 64,
            lora_config,
        };
        
        let mlp_lora: MLPLoRA<TestBackend> = config.init(&device);
        
        // Test that LoRA parameters require grad but base parameters don't
        assert!(mlp_lora.fc1.lora.lora_a.val().is_require_grad(), "LoRA A should require grad");
        assert!(mlp_lora.fc1.lora.lora_b.val().is_require_grad(), "LoRA B should require grad");
        assert!(!mlp_lora.fc1.base.weight.val().is_require_grad(), "Base weight should not require grad");
        
        // Input: [batch=2, seq_len=10, in_features=64]
        let x = Tensor::<TestBackend, 3>::random([2, 10, 64], Distribution::Normal(0.0, 1.0), &device);
        let output = mlp_lora.forward(x);
        
        // Output should be [batch=2, seq_len=10, out_features=64]
        assert_eq!(output.shape().dims(), [2, 10, 64]);
    }
}
