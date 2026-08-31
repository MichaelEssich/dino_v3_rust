//! Library crate for the DINO v3 horse pose-estimation project.
//!
//! Re-exports the public modules so the CLI and example binaries can share
//! the model, dataset, and metric implementations.

pub mod models;
pub mod utils;
pub mod datasets;
pub mod metrics;
pub mod serve;
