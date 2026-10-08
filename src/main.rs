#![recursion_limit = "256"]
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::doc_markdown,
    clippy::too_many_lines,
    clippy::items_after_statements
)]

mod data;
mod dataset;
mod distill;
mod embed;
mod eval;
mod inference;
mod loss;
mod model;
mod tokenize;
mod training;

use anyhow::Result;
use clap::{Parser, Subcommand};
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(
    name = "legal-learn",
    about = "Train Korean legal embeddings with Burn"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Inspect the dataset and report training-relevant stats
    Inspect {
        /// Path to .qmd/data.db
        #[arg(long, default_value = "../legal-ko/.qmd/data.db")]
        db: String,

        /// Output as JSON
        #[arg(long)]
        json: bool,
    },

    /// Train the embedding model from legal-ko data
    Train {
        /// Path to .qmd/data.db
        #[arg(long, default_value = "../legal-ko/.qmd/data.db")]
        db: String,

        /// Output directory for checkpoints
        #[arg(long, default_value = "checkpoints")]
        output: String,

        /// Number of training epochs
        #[arg(long, default_value_t = 10)]
        epochs: usize,

        /// Batch size
        #[arg(long, default_value_t = 32)]
        batch_size: usize,

        /// Learning rate
        #[arg(long, default_value_t = 1e-4)]
        lr: f64,

        /// Limit the number of extracted training pairs for fast debugging
        #[arg(long)]
        limit: Option<usize>,

        /// Use a small model (2 layers, 128 dim) for fast iteration
        #[arg(long)]
        small: bool,

        /// Number of linear warmup steps (0 = no warmup, cosine only)
        #[arg(long, default_value_t = 0)]
        warmup_steps: usize,
    },

    /// Export trained embeddings back into data.db
    Export {
        /// Path to .qmd/data.db
        #[arg(long, default_value = "../legal-ko/.qmd/data.db")]
        db: String,

        /// Checkpoint directory to load model from
        #[arg(long)]
        checkpoint: String,

        /// Use small model config (must match training)
        #[arg(long)]
        small: bool,
    },

    /// Generate teacher embeddings using llama-embedding
    DistillGenerate {
        /// Path to .qmd/data.db
        #[arg(long, default_value = "../legal-ko/.qmd/data.db")]
        db: String,

        /// Output JSONL file for teacher embeddings
        #[arg(long, default_value = "checkpoints/teacher_embeddings.jsonl")]
        output: String,

        /// Path to GGUF model for llama-embedding
        #[arg(long)]
        model: Option<String>,

        /// llama-embedding executable (must be a build with gemma-embedding2 support,
        /// i.e. llama.cpp master)
        #[arg(long, default_value = distill::DEFAULT_LLAMA_EMBEDDING_BIN)]
        llama_embedding_bin: String,

        /// Batch size for llama-embedding calls
        #[arg(long, default_value_t = 8)]
        batch_size: usize,

        /// Limit number of training pairs
        #[arg(long)]
        limit: Option<usize>,
    },

    /// Train student model via distillation from teacher embeddings
    DistillTrain {
        /// Path to .qmd/data.db (for tokenizer training)
        #[arg(long, default_value = "../legal-ko/.qmd/data.db")]
        db: String,

        /// Path to teacher embeddings JSONL
        #[arg(long, default_value = "checkpoints/teacher_embeddings.jsonl")]
        teacher: String,

        /// Output directory for checkpoints
        #[arg(long, default_value = "checkpoints")]
        output: String,

        /// Number of training epochs
        #[arg(long, default_value_t = 10)]
        epochs: usize,

        /// Batch size. Default 16, not 32: at 32 the full model's per-step
        /// autodiff working set (~2.4 GB) is not reusable by the Metal memory
        /// pool between per-step syncs and each step degrades to ~68 s
        /// (measured) versus ~4.4 s at 16 — the same per-text cost as burn
        /// 0.21 at twice the negatives.
        #[arg(long, default_value_t = 16)]
        batch_size: usize,

        /// Learning rate
        #[arg(long, default_value_t = 1e-4)]
        lr: f64,

        /// Use a small model
        #[arg(long)]
        small: bool,

        /// Weight of an in-batch InfoNCE term over training pairs. Default 0:
        /// measured on this corpus it degrades the student (MRR 0.064 → 0.023,
        /// recall@10 16% → 4%, n=200) because 65% of precedent pairs share
        /// their positive with another pair (민법 제750조 alone backs 191 of
        /// them), so in-batch "negatives" are often the exact text of a real
        /// positive — an objective no deterministic encoder can win. MSE-only
        /// distillation preserves the teacher's separation and matches the
        /// burn 0.21 recipe that produced the best checkpoint so far.
        #[arg(long, default_value_t = 0.0)]
        contrastive_weight: f64,
    },

    /// Embed queries as JSONL on stdin ("{\"text\": …}") to JSONL on stdout
    Embed {
        /// Checkpoint directory to load model and tokenizer from
        #[arg(long, default_value = "checkpoints")]
        checkpoint: String,

        /// Use small model config (must match training)
        #[arg(long)]
        small: bool,

        /// Queries per GPU batch
        #[arg(long, default_value_t = 8)]
        batch_size: usize,
    },

    /// Export the corpus and its stored embeddings as JSONL for downstream search
    ExportJsonl {
        /// Path to .qmd/data.db
        #[arg(long, default_value = "../legal-ko/.qmd/data.db")]
        db: String,

        /// Output JSONL file
        #[arg(long, default_value = "legal-corpus.jsonl")]
        out: String,

        /// Only export vectors stored under this model name
        #[arg(long, default_value = "legal-learn-v1")]
        model: String,

        /// Limit the number of records written
        #[arg(long)]
        limit: Option<usize>,
    },

    /// Evaluate retrieval quality (MRR, recall@k) on held-out pairs
    Eval {
        /// Path to .qmd/data.db
        #[arg(long, default_value = "../legal-ko/.qmd/data.db")]
        db: String,

        /// Checkpoint directory to load model from
        #[arg(long, default_value = "checkpoints")]
        checkpoint: String,

        /// Use small model config
        #[arg(long)]
        small: bool,

        /// Number of eval pairs (sampled from tail of dataset)
        #[arg(long, default_value_t = 100)]
        n: usize,
    },
}

fn main() -> Result<()> {
    // Logs go to stderr, never stdout: the `embed` subcommand's stdout is a
    // JSONL protocol that a consumer parses, and a tracing line landing in
    // it would corrupt every record after the first. stderr is also where
    // logs belong for every other subcommand, whose stdout may be piped.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(EnvFilter::from_default_env())
        .init();

    let cli = Cli::parse();

    match cli.command {
        Command::Inspect { db, json } => {
            let stats = data::inspect_corpus(&db)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&stats)?);
            } else {
                println!("DB: {db}");
                println!("Active documents: {}", stats.documents);
                println!("Precedent documents: {}", stats.precedent_documents);
                println!("Law documents: {}", stats.law_documents);
                println!("Training pairs: {}", stats.training_pairs);
            }
        }
        Command::Train {
            db,
            output,
            epochs,
            batch_size,
            lr,
            limit,
            small,
            warmup_steps,
        } => {
            tracing::info!(db = %db, epochs, batch_size, lr, limit, small, warmup_steps, "starting training");
            training::run(&training::TrainConfig {
                db_path: db,
                output_dir: output,
                epochs,
                batch_size,
                lr,
                pair_limit: limit,
                small,
                warmup_steps,
            })?;
        }
        Command::Export {
            db,
            checkpoint,
            small,
        } => {
            tracing::info!(db = %db, checkpoint = %checkpoint, small, "exporting embeddings");
            training::export(&db, &checkpoint, small)?;
        }
        Command::DistillGenerate {
            db,
            output,
            model,
            llama_embedding_bin,
            batch_size,
            limit,
        } => {
            let model_path = model.unwrap_or_else(distill::default_teacher_model);
            tracing::info!(
                db = %db,
                model = %model_path,
                bin = %llama_embedding_bin,
                "generating teacher embeddings"
            );
            distill::generate_teachers(&distill::TeacherConfig {
                db_path: db,
                output_path: output,
                model_path,
                bin: llama_embedding_bin,
                batch_size,
                limit,
            })?;
        }
        Command::DistillTrain {
            db,
            teacher,
            output,
            epochs,
            batch_size,
            lr,
            small,
            contrastive_weight,
        } => {
            tracing::info!(
                teacher = %teacher,
                epochs,
                contrastive_weight,
                "starting distillation training"
            );
            distill::train_distill(&distill::DistillTrainConfig {
                db_path: db,
                teacher_path: teacher,
                output_dir: output,
                epochs,
                batch_size,
                lr,
                small,
                contrastive_weight,
            })?;
        }
        Command::ExportJsonl {
            db,
            out,
            model,
            limit,
        } => {
            tracing::info!(db = %db, out = %out, model = %model, limit, "exporting passages as JSONL");
            let written = data::export_jsonl(&db, &out, &model, limit)?;
            println!("wrote {written} passages to {out}");
        }
        Command::Embed {
            checkpoint,
            small,
            batch_size,
        } => {
            tracing::info!(checkpoint = %checkpoint, small, batch_size, "embedding stdin queries");
            embed::run(&checkpoint, small, batch_size)?;
        }
        Command::Eval {
            db,
            checkpoint,
            small,
            n,
        } => {
            tracing::info!(checkpoint = %checkpoint, n, small, "evaluating retrieval quality");
            eval::evaluate(&db, &checkpoint, small, n)?;
        }
    }

    Ok(())
}
