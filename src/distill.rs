//! Distillation from a llama.cpp teacher model.
//!
//! Uses `llama-embedding` to generate teacher embeddings from a large model
//! (EmbeddingGemma 2 or Qwen3-0.6B), then trains the Burn student model to
//! reproduce them via MSE loss.
//!
//! Requires a llama.cpp build with `gemma-embedding2` support, which is
//! master-only (absent from the 0.5.0 and 0.6.0 releases).

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::sync::Arc;

use anyhow::{Context, Result};
use burn::optim::{AdamConfig, GradientsParams};
use burn::prelude::*;

use crate::data;
use crate::loss;
use crate::model::{self, EmbeddingModelConfig};
use crate::tokenize::{self, MAX_SEQ_LEN, VOCAB_SIZE};

/// Default teacher model path (EmbeddingGemma 2 Q8_0), relative to home.
///
/// Text-only backbone (270M params). Q8_0 avoids the float16 overflow hazard
/// the model card warns about — the model silently returns NaN in fp16.
/// The `mmproj-*` files are the vision/audio towers and are not needed here.
const DEFAULT_TEACHER_MODEL_SUFFIX: &str = ".cache/huggingface/hub/models--ggml-org--embeddinggemma-2-GGUF/snapshots/bfcd298762cc34d0357ece5ebdd31791a3a374d8/embeddinggemma-2-Q8_0.gguf";

/// Resolve the default teacher model path using $HOME.
pub fn default_teacher_model() -> String {
    let home = std::env::var("HOME").unwrap_or_else(|_| "~".to_string());
    format!("{home}/{DEFAULT_TEACHER_MODEL_SUFFIX}")
}

/// Task prefix for EmbeddingGemma 2.
///
/// v2 is trained with task instructions prepended to the input, so the same
/// prefix is applied to both sides of each pair.
///
/// The `search result` prefix measured best on Korean legal pairs (positive
/// vs off-topic margin +0.326, vs +0.304 unprefixed and +0.181 for
/// `sentence similarity`, which inflates negatives along with positives).
/// The model card also reserves `sentence similarity` for pure STS and
/// advises against it for retrieval, which is what anchor -> referenced
/// statute pairs are.
const TEACHER_PREFIX: &str = "task: search result | query: ";

/// Default `llama-embedding` executable name, resolved via PATH.
pub const DEFAULT_LLAMA_EMBEDDING_BIN: &str = "llama-embedding";

/// Configuration for teacher embedding generation.
pub struct TeacherConfig {
    pub db_path: String,
    pub output_path: String,
    pub model_path: String,
    pub bin: String,
    pub batch_size: usize,
    pub limit: Option<usize>,
}

/// Configuration for distillation training.
pub struct DistillTrainConfig {
    pub db_path: String,
    pub teacher_path: String,
    pub output_dir: String,
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub small: bool,
    /// Weight of the contrastive InfoNCE term over training pairs.
    ///
    /// MSE-only distillation (weight 0) lets an underfit student settle on
    /// the teacher corpus-mean direction and collapse the embedding space:
    /// measured on the first distilled-mid run, one direction carried 99.83%
    /// of every vector and top-5 retrieval was arbitrary. The contrastive
    /// term's gradient is invariant to batch-shared directions (the mean
    /// cancels), so it directly rewards the discriminative residual.
    pub contrastive_weight: f64,
}

/// A single distillation sample: text + teacher embedding.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TeacherSample {
    pub text: String,
    pub embedding: Vec<f32>,
}

/// Generate teacher embeddings for all training texts using llama-embedding.
pub fn generate_teachers(cfg: &TeacherConfig) -> Result<()> {
    // Collect all unique texts from training pairs
    let pairs = data::load_pairs_limited(&cfg.db_path, cfg.limit)?;
    let mut texts: Vec<String> = Vec::new();
    for pair in &pairs {
        texts.push(pair.anchor.clone());
        texts.push(pair.positive.clone());
    }
    // Deduplicate
    texts.sort();
    texts.dedup();

    tracing::info!(texts = texts.len(), "generating teacher embeddings");

    let mut samples: Vec<TeacherSample> = Vec::new();

    // Process in batches using llama-embedding
    for chunk in texts.chunks(cfg.batch_size) {
        let embeddings = run_llama_embedding(&cfg.bin, &cfg.model_path, chunk)?;
        for (text, emb) in chunk.iter().zip(embeddings) {
            samples.push(TeacherSample {
                text: text.clone(),
                embedding: emb,
            });
        }

        if samples.len() % 1000 < cfg.batch_size {
            tracing::info!(progress = samples.len(), total = texts.len(), "generating");
        }
    }

    // Save to JSON lines file
    std::fs::create_dir_all(
        std::path::Path::new(&cfg.output_path)
            .parent()
            .unwrap_or(std::path::Path::new(".")),
    )?;
    let file = std::fs::File::create(&cfg.output_path)
        .with_context(|| format!("creating output: {}", cfg.output_path))?;
    let mut writer = std::io::BufWriter::new(file);
    for sample in &samples {
        serde_json::to_writer(&mut writer, sample)?;
        writeln!(writer)?;
    }

    tracing::info!(
        count = samples.len(),
        path = %cfg.output_path,
        "teacher embeddings saved"
    );
    Ok(())
}

/// Max characters per text sent to llama-embedding (context window safety).
const MAX_TEXT_CHARS: usize = 512;

/// Run llama-embedding on a batch of texts and return their embeddings.
fn run_llama_embedding(bin: &str, model_path: &str, texts: &[String]) -> Result<Vec<Vec<f32>>> {
    let separator = "<#sep#>";
    // Truncate each text to fit within context window
    let truncated: Vec<String> = texts
        .iter()
        .map(|t| {
            format!(
                "{TEACHER_PREFIX}{}",
                t.chars().take(MAX_TEXT_CHARS).collect::<String>()
            )
        })
        .collect();
    let combined = truncated.join(separator);

    let output = Command::new(bin)
        .args([
            "--model",
            model_path,
            "--pooling",
            "mean",
            "--embd-normalize",
            "2",
            "--embd-output-format",
            "json",
            "--embd-separator",
            separator,
            "--prompt",
            &combined,
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .context("failed to run llama-embedding")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("unknown model architecture") {
            anyhow::bail!(
                "{bin} does not support this model architecture. \
                 EmbeddingGemma 2 needs `gemma-embedding2`, which is only in \
                 llama.cpp master (absent from the 0.5.0 and 0.6.0 releases). \
                 Build llama.cpp from master and pass its llama-embedding via \
                 --llama-embedding-bin. Underlying error: {stderr}"
            );
        }
        anyhow::bail!("{bin} failed: {stderr}");
    }

    let stdout = String::from_utf8(output.stdout).context("invalid utf8 from llama-embedding")?;

    // Parse OpenAI-style response: {"data": [{"embedding": [...]}, ...]}
    let parsed: serde_json::Value =
        serde_json::from_str(&stdout).context("parsing llama-embedding JSON output")?;

    let data = parsed
        .get("data")
        .and_then(|v| v.as_array())
        .context("missing 'data' array in llama-embedding output")?;

    let mut embeddings = Vec::new();
    for obj in data {
        let emb = obj
            .get("embedding")
            .and_then(|v| v.as_array())
            .context("missing embedding field in response object")?;
        let values: Vec<f32> = emb
            .iter()
            .filter_map(|v| v.as_f64().map(|f| f as f32))
            .collect();
        embeddings.push(values);
    }

    Ok(embeddings)
}

/// Fit a teacher embedding to the student's output dim, re-normalizing.
///
/// The teacher emits a unit-length 768-dim vector; Matryoshka truncation to
/// the student's 384 dims keeps only the leading components and discards
/// ~21% of the norm (measured). Slicing without re-normalizing leaves a
/// per-sample varying magnitude, so the MSE target is no longer unit-length
/// and the student learns the wrong scale. Both EmbeddingGemma 2 and Gemini
/// Embedding 2 document re-normalization as required after truncation.
fn fit_teacher_dims(embedding: &[f32]) -> Vec<f32> {
    let target = crate::model::EMBED_DIM;
    let mut fitted: Vec<f32> = embedding.iter().take(target).copied().collect();
    fitted.resize(target, 0.0);

    let norm = fitted.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > f32::EPSILON {
        for x in &mut fitted {
            *x /= norm;
        }
    }
    fitted
}

/// Train the student model via distillation against teacher embeddings.
pub fn train_distill(cfg: &DistillTrainConfig) -> Result<()> {
    // Autodiff must be enabled on the training device so the student's
    // parameters record a graph for MSE backward.
    let device = Device::wgpu(DeviceKind::DefaultDevice).autodiff();

    // Load teacher embeddings
    let file = std::fs::File::open(&cfg.teacher_path)
        .with_context(|| format!("opening teacher file: {}", cfg.teacher_path))?;
    let reader = BufReader::new(file);

    let mut samples: Vec<TeacherSample> = Vec::new();
    for line in reader.lines() {
        let line = line?;
        if !line.is_empty() {
            let sample: TeacherSample =
                serde_json::from_str(&line).context("parsing teacher sample")?;
            samples.push(sample);
        }
    }

    tracing::info!(samples = samples.len(), "loaded teacher embeddings");
    if let Some(sample) = samples.first() {
        let fitted = fit_teacher_dims(&sample.embedding);
        let norm = fitted.iter().map(|x| x * x).sum::<f32>().sqrt();
        tracing::info!(
            teacher_dim = sample.embedding.len(),
            student_dim = crate::model::EMBED_DIM,
            renormalized_norm = norm,
            "teacher targets fitted to student dim"
        );
    }

    let teacher_map: HashMap<String, Vec<f32>> =
        samples.into_iter().map(|s| (s.text, s.embedding)).collect();

    // Reconstruct the (anchor, positive) pairs these teachers were
    // generated from: a pair trains when both of its texts have a teacher
    // embedding. The pair structure is what the contrastive term needs —
    // MSE alone never looks at it.
    let pairs: Vec<data::TextPair> = data::load_pairs(&cfg.db_path)?
        .into_iter()
        .filter(|p| teacher_map.contains_key(&p.anchor) && teacher_map.contains_key(&p.positive))
        .collect();
    anyhow::ensure!(
        !pairs.is_empty(),
        "no training pairs matched the teacher embeddings — regenerate teachers first"
    );
    tracing::info!(pairs = pairs.len(), "distillation pairs reconstructed");

    // Tokenizer
    let tokenizer_path = format!("{}/tokenizer.json", cfg.output_dir);
    std::fs::create_dir_all(&cfg.output_dir)?;
    let tokenizer = Arc::new(tokenize::get_tokenizer(&cfg.db_path, &tokenizer_path)?);

    // Model
    let model_config = if cfg.small {
        EmbeddingModelConfig {
            vocab_size: VOCAB_SIZE,
            max_seq_len: MAX_SEQ_LEN,
            d_model: 128,
            n_layers: 2,
            n_heads: 4,
            d_ff: 512,
            dropout: 0.1,
        }
    } else {
        EmbeddingModelConfig {
            vocab_size: VOCAB_SIZE,
            max_seq_len: MAX_SEQ_LEN,
            d_model: 384,
            n_layers: 6,
            n_heads: 6,
            d_ff: 1536,
            dropout: 0.1,
        }
    };
    let mut model = model_config.init(&device);

    // Optimizer
    let mut optim = AdamConfig::new().init();

    // batch_size counts PAIRS: each step sends both sides of every pair
    // through the model (2 × batch_size texts).
    //
    // LOG_EVERY throttles the per-step progress log only; the losses are
    // read back every step regardless (see the loop body for why that sync
    // cannot be deferred).
    const LOG_EVERY: usize = 50;
    let mut step_total = 0usize;

    for epoch in 0..cfg.epochs {
        let mut epoch_mse = 0.0f64;
        let mut epoch_loss = 0.0f64;
        let mut sample_count = 0usize;
        let mut batch_count = 0usize;

        for pair_chunk in pairs.chunks(cfg.batch_size) {
            let batch_size = pair_chunk.len();

            // Tokenize both sides and collect each side's fitted teacher target
            let mut anchor_ids = Vec::with_capacity(batch_size * MAX_SEQ_LEN);
            let mut anchor_mask = Vec::with_capacity(batch_size * MAX_SEQ_LEN);
            let mut positive_ids = Vec::with_capacity(batch_size * MAX_SEQ_LEN);
            let mut positive_mask = Vec::with_capacity(batch_size * MAX_SEQ_LEN);
            let mut anchor_teacher = Vec::with_capacity(batch_size * model::EMBED_DIM);
            let mut positive_teacher = Vec::with_capacity(batch_size * model::EMBED_DIM);

            for pair in pair_chunk {
                let (ids, mask) = tokenize::encode(&tokenizer, &pair.anchor);
                anchor_ids.extend(ids.iter().map(|&v| v as i64));
                anchor_mask.extend_from_slice(&mask);
                let (ids, mask) = tokenize::encode(&tokenizer, &pair.positive);
                positive_ids.extend(ids.iter().map(|&v| v as i64));
                positive_mask.extend_from_slice(&mask);
                // The pair filter above guarantees both lookups succeed.
                anchor_teacher.extend_from_slice(&fit_teacher_dims(
                    teacher_map
                        .get(&pair.anchor)
                        .expect("filtered pairs have teachers"),
                ));
                positive_teacher.extend_from_slice(&fit_teacher_dims(
                    teacher_map
                        .get(&pair.positive)
                        .expect("filtered pairs have teachers"),
                ));
            }

            let anchor_ids_tensor = Tensor::<1, Int>::from_data(
                TensorData::new(anchor_ids, [batch_size * MAX_SEQ_LEN]),
                &device,
            )
            .reshape([batch_size, MAX_SEQ_LEN]);

            let anchor_mask_tensor =
                Tensor::<1, Bool>::from_data(TensorData::from(anchor_mask.as_slice()), &device)
                    .reshape([batch_size, MAX_SEQ_LEN]);

            let positive_ids_tensor = Tensor::<1, Int>::from_data(
                TensorData::new(positive_ids, [batch_size * MAX_SEQ_LEN]),
                &device,
            )
            .reshape([batch_size, MAX_SEQ_LEN]);

            let positive_mask_tensor =
                Tensor::<1, Bool>::from_data(TensorData::from(positive_mask.as_slice()), &device)
                    .reshape([batch_size, MAX_SEQ_LEN]);

            let anchor_target = Tensor::<2>::from_data(
                TensorData::new(anchor_teacher, [batch_size, model::EMBED_DIM]),
                &device,
            );
            let positive_target = Tensor::<2>::from_data(
                TensorData::new(positive_teacher, [batch_size, model::EMBED_DIM]),
                &device,
            );

            // Forward pass on both sides
            let student_anchor = model.forward(anchor_ids_tensor, anchor_mask_tensor);
            let student_positive = model.forward(positive_ids_tensor, positive_mask_tensor);

            // MSE term: absolute alignment with the teacher geometry.
            let mse_anchor = (student_anchor.clone() - anchor_target)
                .powf_scalar(2.0)
                .mean();
            let mse_positive = (student_positive.clone() - positive_target)
                .powf_scalar(2.0)
                .mean();
            let mse = (mse_anchor + mse_positive) / 2.0;

            let total = if cfg.contrastive_weight > 0.0 {
                // Optional contrastive term: in-batch Matryoshka InfoNCE over
                // the pair structure. In-batch negatives are only true
                // negatives when positives are unique across the batch; on
                // this corpus 65% of precedent pairs share their positive
                // with another pair, so batches routinely contain
                // "negatives" that are the exact text of some anchor's
                // positive — the term then punishes the model for what no
                // encoder can fix and measurably degrades the student
                // (default weight 0; see the CLI help for the numbers).
                let contrastive =
                    loss::matryoshka_loss(&student_anchor, &student_positive, model::TAU).mean();
                mse.clone() + contrastive * cfg.contrastive_weight
            } else {
                mse.clone()
            };

            // Backward and optimize
            let grads = total.backward();
            let grads_params = GradientsParams::from_grads(grads, &model);
            model = optim.step(cfg.lr, model, grads_params);

            batch_count += 1;
            step_total += 1;

            // Read the losses back EVERY step. Each readback is a device
            // sync, and cubecl frees a step's autodiff intermediates only
            // once the command queue drains: deferring the sync (as an
            // earlier LOG_EVERY gate did) lets the full model queue dozens
            // of gigabytes of pending buffers, at which point Metal stops
            // making forward progress and the first readback never returns
            // — observed as a wedged full-model run while the small model
            // (whose working set fits) trained on happily. Logging stays
            // throttled to every LOG_EVERY steps; reading two scalars costs
            // milliseconds against seconds of compute per step. The
            // chance-level contrastive value is ln(batch_size) — watch
            // loss − mse descend below it to see the space separating.
            let mse_value: f64 = mse
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .context("reading distillation mse")?[0] as f64;
            let loss_value: f64 = total
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .context("reading distillation loss")?[0] as f64;
            epoch_mse += mse_value;
            epoch_loss += loss_value;
            sample_count += 1;

            let last_chunk = pair_chunk.len() < cfg.batch_size;
            if step_total.is_multiple_of(LOG_EVERY) || last_chunk {
                tracing::info!(
                    epoch = epoch + 1,
                    step = batch_count,
                    mse = format!("{mse_value:.6}"),
                    loss = format!("{loss_value:.4}"),
                    "distillation progress"
                );
            }
        }

        let samples = sample_count.max(1) as f64;
        tracing::info!(
            epoch = epoch + 1,
            avg_mse = epoch_mse / samples,
            avg_loss = epoch_loss / samples,
            "distillation epoch complete"
        );

        // Per-epoch artifact: a kill loses at most one epoch, and the latest
        // artifact is always evaluable/exportable as-is.
        let epoch_path = format!("{}/model_distilled_epoch_{}", cfg.output_dir, epoch + 1);
        model
            .clone()
            .save_file(&epoch_path)
            .map_err(|e| anyhow::anyhow!("saving epoch model: {e}"))?;
    }

    // Save model (burnpack record, native to burn 0.22+)
    let final_path = format!("{}/model_distilled", cfg.output_dir);
    model
        .save_file(&final_path)
        .map_err(|e| anyhow::anyhow!("saving distilled model: {e}"))?;

    tracing::info!(path = %final_path, "distillation complete");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::fit_teacher_dims;

    /// Teacher vectors are unit-length; the 384-dim slice must be too.
    #[test]
    fn truncating_to_student_dim_preserves_unit_norm() {
        let teacher: Vec<f32> = (0..768).map(|i| ((i as f32) * 0.017).sin()).collect();
        let teacher_norm = teacher.iter().map(|x| x * x).sum::<f32>().sqrt();
        let teacher: Vec<f32> = teacher.iter().map(|x| x / teacher_norm).collect();

        let fitted = fit_teacher_dims(&teacher);
        let norm = fitted.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert_eq!(fitted.len(), crate::model::EMBED_DIM);
        assert!((norm - 1.0).abs() < 1e-5, "norm was {norm}");
    }

    /// Without re-normalization the slice keeps only ~79% of the norm.
    #[test]
    fn raw_slice_would_lose_magnitude() {
        let teacher: Vec<f32> = (0..768).map(|i| ((i as f32) * 0.017).cos()).collect();
        let teacher_norm = teacher.iter().map(|x| x * x).sum::<f32>().sqrt();
        let teacher: Vec<f32> = teacher.iter().map(|x| x / teacher_norm).collect();

        let raw: f32 = teacher[..crate::model::EMBED_DIM]
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt();
        assert!(raw < 1.0, "expected the raw slice to lose magnitude");
    }

    /// Direction is preserved: re-normalizing must not rotate the vector.
    #[test]
    fn renormalization_preserves_direction() {
        let teacher: Vec<f32> = (0..768).map(|i| (i as f32) * 0.01).collect();
        let fitted = fit_teacher_dims(&teacher);

        let dot: f32 = teacher[..crate::model::EMBED_DIM]
            .iter()
            .zip(fitted.iter())
            .map(|(a, b)| a * b)
            .sum();
        let a_norm = teacher[..crate::model::EMBED_DIM]
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt();
        assert!((dot / a_norm - 1.0).abs() < 1e-5);
    }

    /// An all-zero teacher must not produce NaNs.
    #[test]
    fn zero_vector_is_safe() {
        let fitted = fit_teacher_dims(&vec![0.0; 768]);
        assert_eq!(fitted.len(), crate::model::EMBED_DIM);
        assert!(fitted.iter().all(|x| x.is_finite()));
    }

    /// A teacher already at 384 dims passes through unchanged.
    #[test]
    fn already_fitted_dim_is_a_no_op() {
        let teacher: Vec<f32> = (0..crate::model::EMBED_DIM)
            .map(|i| (i as f32) * 0.05)
            .collect();
        let norm = teacher.iter().map(|x| x * x).sum::<f32>().sqrt();
        let teacher: Vec<f32> = teacher.iter().map(|x| x / norm).collect();
        let expected = teacher.clone();

        let fitted = fit_teacher_dims(&teacher);
        for (a, b) in fitted.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }
}
