//! legal-learn core: training, inference and corpus access for Korean legal
//! embeddings.
//!
//! The binary (`src/main.rs`) is a thin CLI over these modules. The
//! `crates/chat-gui` crate links this library to embed queries in-process
//! rather than shelling out to the CLI.

pub mod data;
pub mod dataset;
pub mod distill;
pub mod embed;
pub mod eval;
pub mod inference;
pub mod loss;
pub mod model;
pub mod tokenize;
pub mod training;
