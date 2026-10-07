//! Migrate legacy burn 0.21 MessagePack (`.mpk`) model checkpoints to
//! SafeTensors, so the burn 0.22 binary can load them.
//!
//! burn 0.22 removed the old recorders and cannot read `.mpk` files. The
//! documented migration path (Burn book, "Migrating checkpoints") is: load
//! the checkpoint with burn 0.21, export through `burn-store` as SafeTensors,
//! then load those weights in the 0.22 model via `burn::store::SafetensorsStore`.
//!
//! Run from the repo root:
//! ```text
//! cargo run --manifest-path tools/migrate-mpk/Cargo.toml -- \
//!     --checkpoint-dir checkpoints/distilled-mid --name model_distilled [--small]
//! ```
//! writes `checkpoints/distilled-mid/model_distilled.safetensors`, which
//! `inference::load_model` picks up automatically.

use anyhow::{Context, Result};
use burn::module::Module;
use burn::prelude::*;
use burn::record::{HalfPrecisionSettings, NamedMpkFileRecorder};
use burn_store::{ModuleSnapshot, SafetensorsStore};
use clap::Parser;

mod model_021;

use model_021::EmbeddingModelConfig;

/// CPU backend for the 0.21 model: records are device-independent, so the
/// weights can be read and re-serialized without a GPU.
type B = burn::backend::NdArray;

#[derive(Parser)]
#[command(
    name = "migrate-mpk",
    about = "Migrate burn 0.21 .mpk checkpoints to SafeTensors for burn 0.22"
)]
struct Cli {
    /// Checkpoint directory holding the .mpk record
    #[arg(long)]
    checkpoint_dir: String,

    /// Record name inside the directory (file {name}.mpk)
    #[arg(long, default_value = "model_distilled")]
    name: String,

    /// Use the small model config (must match training)
    #[arg(long)]
    small: bool,

    /// Output safetensors path (default: {checkpoint_dir}/{name}.safetensors)
    #[arg(long)]
    out: Option<String>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let device = Device::<B>::default();

    let config = if cli.small {
        EmbeddingModelConfig {
            vocab_size: 32_000,
            max_seq_len: 512,
            d_model: 128,
            n_layers: 2,
            n_heads: 4,
            d_ff: 512,
            dropout: 0.1,
        }
    } else {
        EmbeddingModelConfig {
            vocab_size: 32_000,
            max_seq_len: 512,
            d_model: 384,
            n_layers: 6,
            n_heads: 6,
            d_ff: 1536,
            dropout: 0.1,
        }
    };
    let model = config.init::<B>(&device);

    // CompactRecorder in 0.21 is NamedMpkFileRecorder<HalfPrecisionSettings>;
    // load_file appends the recorder's `.mpk` extension to the path.
    let src = format!("{}/{}", cli.checkpoint_dir, cli.name);
    let recorder = NamedMpkFileRecorder::<HalfPrecisionSettings>::default();
    let model = model
        .load_file(&src, &recorder, &device)
        .with_context(|| format!("loading legacy record {src}.mpk"))?;

    let out = cli
        .out
        .unwrap_or_else(|| format!("{}/{}.safetensors", cli.checkpoint_dir, cli.name));
    let mut store = SafetensorsStore::from_file(&out);
    model
        .save_into(&mut store)
        .with_context(|| format!("exporting weights to {out}"))?;

    println!("migrated {src}.mpk → {out}");
    Ok(())
}
