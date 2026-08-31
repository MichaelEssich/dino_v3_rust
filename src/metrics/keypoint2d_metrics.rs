//! Percentage of Correct Keypoints (PCK) metric.
//!
//! Multi-subject keypoint-level matching: extracts all peaks from
//! predicted and target heatmaps, matches each target peak to the nearest
//! predicted peak of the same joint type, and counts a keypoint as correct
//! when the distance is below a threshold (given in image-space pixels
//! and scaled to heatmap space internally).

use std::sync::Arc;

use burn::{
    prelude::*,
    train::metric::{
        Metric, MetricAttributes, Numeric, NumericAttributes, NumericEntry,
        state::{FormatOptions, NumericMetricState},
    },
};

/// Percentage of Correct Keypoints (PCK) metric for Burn's training loop.
#[derive(Clone)]
pub struct PCKMetric<B: Backend> {
    name: Arc<String>,
    state: NumericMetricState,
    _b: B,
    threshold: usize,
    image_size: usize,
}

/// Input for [`PCKMetric`]: predicted and target heatmaps.
pub struct PCKInput<B: Backend> {
    pub tensor: Tensor<B, 4>,
    pub targets: Tensor<B, 4>,
}

impl<B: Backend> PCKMetric<B> {
    /// Create the metric.
    ///
    /// `threshold` is in image-space pixels. The metric internally scales it
    /// to heatmap-space based on the ratio `image_size / heatmap_size`.
    pub fn new(threshold: usize, image_size: usize) -> Self {
        Self {
            name: Arc::new("PCK".to_string()),
            state: NumericMetricState::default(),
            _b: Default::default(),
            threshold,
            image_size,
        }
    }
}

impl<B: Backend> Metric for PCKMetric<B> {
    type Input = PCKInput<B>;

    fn name(&self) -> burn::train::metric::MetricName {
        self.name.clone()
    }

    fn update(
        &mut self,
        item: &Self::Input,
        _metadata: &burn::train::metric::MetricMetadata,
    ) -> burn::train::metric::SerializedEntry {
        // Derive n_keypoints from target shape: [B, n_kp, H, W]
        let n_kp = item.targets.shape()[1];
        let batch_size = item.tensor.shape()[0];
        let height = item.tensor.shape()[2];
        let width = item.tensor.shape()[3];

        // Scale threshold from image-space to heatmap-space
        let heatmap_size = height as f32;
        let effective_threshold = self.threshold as f32 * heatmap_size / self.image_size as f32;
        let threshold_sq = effective_threshold * effective_threshold;

        // Multi-subject keypoint-level PCK: extract all peaks from both predicted
        // and target heatmaps. For each target peak, find the nearest predicted
        // peak of the same joint type. If within threshold, it's correct.
        // This naturally handles multiple subjects without grouping.
        let pred_kp = item.tensor.clone().slice(s![.., 0..n_kp, .., ..]);
        let target_kp = item.targets.clone().slice(s![.., 0..n_kp, .., ..]);

        let pred_data = pred_kp.into_data().to_vec::<f32>().unwrap();
        let target_data = target_kp.into_data().to_vec::<f32>().unwrap();

        let hw = height * width;
        let mut total_correct = 0usize;
        let mut total_count = 0usize;

        for b in 0..batch_size {
            let pred_peaks = extract_peaks(&pred_data, b, n_kp, height, width, hw, 0.1);
            let target_peaks = extract_peaks(&target_data, b, n_kp, height, width, hw, 0.1);

            for tp in &target_peaks {
                total_count += 1;
                let mut best_dist_sq = f32::MAX;
                for pp in &pred_peaks {
                    if pp.joint_id == tp.joint_id {
                        let dx = pp.x - tp.x;
                        let dy = pp.y - tp.y;
                        let dist_sq = dx * dx + dy * dy;
                        if dist_sq < best_dist_sq {
                            best_dist_sq = dist_sq;
                        }
                    }
                }
                if best_dist_sq <= threshold_sq {
                    total_correct += 1;
                }
            }
        }

        let pck = if total_count > 0 {
            total_correct as f64 / total_count as f64
        } else {
            0.0
        };

        let entry = self
            .state
            .update(pck, batch_size, FormatOptions::new(self.name.clone()));

        entry
    }

    fn clear(&mut self) {
        self.state.reset()
    }

    fn attributes(&self) -> MetricAttributes {
        NumericAttributes {
            unit: None,
            higher_is_better: true,
        }
        .into()
    }
}

impl<B: Backend> Numeric for PCKMetric<B> {
    fn value(&self) -> NumericEntry {
        self.state.current_value()
    }

    fn running_value(&self) -> NumericEntry {
        self.state.running_value()
    }
}

struct Peak {
    joint_id: usize,
    x: f32,
    y: f32,
}

/// Extract all local maxima above threshold from heatmaps data.
/// Returns a list of (joint_id, x, y) peaks for one batch element.
fn extract_peaks(
    data: &[f32],
    batch_idx: usize,
    n_joints: usize,
    height: usize,
    width: usize,
    hw: usize,
    threshold: f32,
) -> Vec<Peak> {
    let mut peaks = Vec::new();
    let batch_offset = batch_idx * n_joints * hw;

    for j in 0..n_joints {
        let channel_offset = batch_offset + j * hw;
        for y in 0..height {
            for x in 0..width {
                let idx = channel_offset + y * width + x;
                let val = data[idx];
                if val <= threshold {
                    continue;
                }

                // Check if local maximum (8-neighborhood)
                let mut is_max = true;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let ny = y as i32 + dy;
                        let nx = x as i32 + dx;
                        if nx < 0 || nx >= width as i32 || ny < 0 || ny >= height as i32 {
                            continue;
                        }
                        let nidx = channel_offset + ny as usize * width + nx as usize;
                        if data[nidx] > val {
                            is_max = false;
                            break;
                        }
                    }
                    if !is_max {
                        break;
                    }
                }

                if is_max {
                    peaks.push(Peak {
                        joint_id: j,
                        x: x as f32,
                        y: y as f32,
                    });
                }
            }
        }
    }

    peaks
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::LibTorch;

    type Backend = LibTorch;

    fn make_metadata() -> burn::train::metric::MetricMetadata {
        burn::train::metric::MetricMetadata {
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
        }
    }

    /// Test that single-subject PCK works correctly: when prediction matches target,
    /// PCK should be 1.0.
    #[test]
    fn test_pck_single_subject_perfect_match() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let n_kp = 22;
        let height = 20usize;
        let width = 20usize;
        let hw = height * width;
        let total_channels = n_kp + 3;

        // Create heatmaps with peaks for all 22 joints at distinct positions
        let mut data = vec![0.0f32; total_channels * hw];
        let idx = |c: usize, y: usize, x: usize| -> usize {
            c * hw + y * width + x
        };

        for j in 0..n_kp {
            let cx = (j % 10) as f32 * 2.0 + 1.0;
            let cy = (j / 10) as f32 * 10.0 + 5.0;
            for y in 0..height {
                for x in 0..width {
                    let dx = x as f32 - cx;
                    let dy = y as f32 - cy;
                    let val = (-(dx * dx + dy * dy) / 2.0).exp();
                    data[idx(j, y, x)] = val;
                }
            }
        }

        // Prediction = target (perfect match)
        let tensor = Tensor::<Backend, 1>::from_data(data.as_slice(), &device)
            .reshape([1, total_channels, height, width]);
        let targets = tensor.clone();

        let mut metric = PCKMetric::<Backend>::new(5, 10);
        let input = PCKInput { tensor, targets };
        metric.update(&input, &make_metadata());

        // With perfect match, PCK should be 1.0
        let val = metric.value().current();
        assert!(
            val > 0.99,
            "PCK should be 1.0 for perfect match, got {}",
            val
        );
    }

    /// Test that multi-subject PCK correctly counts keypoints from 2 subjects.
    /// Both subjects' keypoints should contribute to the PCK calculation.
    #[test]
    fn test_pck_multi_subject_both_subjects_counted() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let n_kp = 22;
        let height = 40usize;
        let width = 40usize;
        let hw = height * width;
        let total_channels = n_kp + 3;

        let mut target_data = vec![0.0f32; n_kp * hw];
        let mut pred_data = vec![0.0f32; total_channels * hw];

        // Subject A: joints at positions in the top-left quadrant
        // Subject B: joints at positions in the bottom-right quadrant
        for j in 0..n_kp {
            // Subject A: joint j at (2+j, 2+j) clamped to grid
            let ax = (j % 5) + 2;
            let ay = (j / 5) + 2;
            // Subject B: joint j offset by 20 pixels
            let bx = ax + 20;
            let by = ay + 20;

            for y in 0..height {
                for x in 0..width {
                    let dx_a = x as f32 - ax as f32;
                    let dy_a = y as f32 - ay as f32;
                    let val_a = (-(dx_a * dx_a + dy_a * dy_a) / 2.0).exp();
                    target_data[j * hw + y * width + x] += val_a;

                    let dx_b = x as f32 - bx as f32;
                    let dy_b = y as f32 - by as f32;
                    let val_b = (-(dx_b * dx_b + dy_b * dy_b) / 2.0).exp();
                    target_data[j * hw + y * width + x] += val_b;
                }
            }
        }

        // Prediction: match all target peaks exactly (copy heatmap channels)
        for c in 0..n_kp {
            for i in 0..hw {
                pred_data[c * hw + i] = target_data[c * hw + i];
            }
        }

        let tensor = Tensor::<Backend, 1>::from_data(pred_data.as_slice(), &device)
            .reshape([1, total_channels, height, width]);
        let targets = Tensor::<Backend, 1>::from_data(target_data.as_slice(), &device)
            .reshape([1, n_kp, height, width]);

        let mut metric = PCKMetric::<Backend>::new(5, 10);
        let input = PCKInput { tensor, targets };
        metric.update(&input, &make_metadata());

        // With perfect match on all 44 peaks (2 subjects x 22 joints), PCK should be 1.0
        let val = metric.value().current();
        assert!(
            val > 0.99,
            "PCK should be 1.0 for perfect multi-subject match, got {}",
            val
        );
    }

    /// Test that PCK correctly handles a prediction that only matches one subject.
    /// PCK should be ~0.5 (22 out of 44 peaks matched).
    #[test]
    fn test_pck_multi_subject_partial_match() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let n_kp = 22;
        let height = 40usize;
        let width = 40usize;
        let hw = height * width;
        let total_channels = n_kp + 3;

        let mut target_data = vec![0.0f32; n_kp * hw];
        let mut pred_data = vec![0.0f32; total_channels * hw];

        // Target: 2 subjects, prediction: only subject A
        for j in 0..n_kp {
            let ax = (j % 5) + 2;
            let ay = (j / 5) + 2;
            let bx = ax + 20;
            let by = ay + 20;

            for y in 0..height {
                for x in 0..width {
                    let dxa = x as f32 - ax as f32;
                    let dya = y as f32 - ay as f32;
                    let val_a = (-(dxa * dxa + dya * dya) / 2.0).exp();
                    let dxb = x as f32 - bx as f32;
                    let dyb = y as f32 - by as f32;
                    let val_b = (-(dxb * dxb + dyb * dyb) / 2.0).exp();
                    target_data[j * hw + y * width + x] += val_a + val_b;
                    pred_data[j * hw + y * width + x] += val_a;
                }
            }
        }

        let tensor = Tensor::<Backend, 1>::from_data(pred_data.as_slice(), &device)
            .reshape([1, total_channels, height, width]);
        let targets = Tensor::<Backend, 1>::from_data(target_data.as_slice(), &device)
            .reshape([1, n_kp, height, width]);

        let mut metric = PCKMetric::<Backend>::new(5, 10);
        let input = PCKInput { tensor, targets };
        metric.update(&input, &make_metadata());

        // 22 out of 44 target peaks matched (Subject A only)
        let val = metric.value().current();
        assert!(
            val > 0.4 && val < 0.6,
            "PCK should be ~0.5 for partial match (22/44), got {}",
            val
        );
    }

    #[test]
    fn test_extract_peaks_finds_multiple_subjects() {
        let n_kp = 1;
        let height = 20usize;
        let width = 20usize;
        let hw = height * width;

        // Heatmap with 2 peaks for joint 0: at (5,5) and (15,15)
        let mut data = vec![0.0f32; n_kp * hw];
        for &(cx, cy) in &[(5, 5), (15, 15)] {
            for y in 0..height {
                for x in 0..width {
                    let dx = x as f32 - cx as f32;
                    let dy = y as f32 - cy as f32;
                    let val = (-(dx * dx + dy * dy) / 2.0).exp();
                    data[0 * hw + y * width + x] += val;
                }
            }
        }

        let peaks = extract_peaks(&data, 0, n_kp, height, width, hw, 0.1);
        assert_eq!(peaks.len(), 2, "Should find 2 peaks for 2 subjects, got {}", peaks.len());
        assert_eq!(peaks[0].joint_id, 0);
        assert_eq!(peaks[1].joint_id, 0);
    }
}
