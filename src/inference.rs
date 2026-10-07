use anyhow::{Context, Result};
use burn::prelude::*;
use burn::store::{ModuleSnapshot, SafetensorsStore};

use crate::model::{EmbeddingModel, EmbeddingModelConfig};
use crate::tokenize::{self, MAX_SEQ_LEN, VOCAB_SIZE};

/// A trained model and the tokenizer it was trained with, ready to embed text.
///
/// The tokenizer is part of the checkpoint directory rather than loaded from
/// elsewhere because the two are one artifact: a model's embedding space is
/// meaningless without the exact vocabulary that produced its token IDs.
pub struct LoadedModel {
    pub model: EmbeddingModel,
    pub tokenizer: tokenizers::Tokenizer,
}

/// model_config is the architecture matching a training run.
///
/// `small` must be passed exactly what training was passed: the checkpoint
/// records weights, not dimensions, so loading a small checkpoint with the
/// full config (or the reverse) fails deep inside Burn with a shape error
/// that never names the actual mistake.
pub fn model_config(small: bool) -> EmbeddingModelConfig {
    if small {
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
    }
}

/// load_model reads a checkpoint directory (tokenizer.json plus a model
/// record) and returns the model ready for inference.
///
/// `model_final` is preferred over `model_distilled`, matching what `train`
/// and `distill-train` each write, so evaluating, exporting and embedding can
/// never quietly load different weights from the same directory.
///
/// Two record formats are accepted, in this order:
/// - `<name>.safetensors` — weights migrated from a legacy burn ≤0.21
///   MessagePack checkpoint via `tools/migrate-mpk` (burn 0.22 cannot read
///   `.mpk` files directly);
/// - `<name>.bpk` — burnpack, the native format written by burn 0.22
///   training runs.
pub fn load_model(checkpoint_dir: &str, small: bool) -> Result<LoadedModel> {
    let device = Device::wgpu(DeviceKind::DefaultDevice);

    let tokenizer_path = format!("{checkpoint_dir}/tokenizer.json");
    let tokenizer = tokenize::load_tokenizer(&tokenizer_path)?;

    let mut model = model_config(small).init(&device);

    let model_path = ["model_final", "model_distilled"]
        .into_iter()
        .map(|name| format!("{checkpoint_dir}/{name}"))
        .find(|path| {
            std::path::Path::new(&format!("{path}.bpk")).exists()
                || std::path::Path::new(&format!("{path}.safetensors")).exists()
        })
        .with_context(|| {
            format!(
                "no model record found in {checkpoint_dir} \
                 (looked for model_final/model_distilled with .safetensors or .bpk). \
                 Legacy .mpk checkpoints from burn 0.21 must be migrated first: \
                 cargo run --manifest-path tools/migrate-mpk/Cargo.toml -- \
                 --checkpoint-dir {checkpoint_dir} --name model_distilled"
            )
        })?;

    let safetensors_path = format!("{model_path}.safetensors");
    if std::path::Path::new(&safetensors_path).exists() {
        tracing::info!(
            checkpoint = %checkpoint_dir,
            record = %safetensors_path,
            small,
            "loading model (migrated safetensors)"
        );
        let mut store = SafetensorsStore::from_file(&safetensors_path);
        model
            .load_from(&mut store)
            .map_err(|e| anyhow::anyhow!("loading safetensors {safetensors_path}: {e}"))?;
    } else {
        tracing::info!(
            checkpoint = %checkpoint_dir,
            record = %format!("{model_path}.bpk"),
            small,
            "loading model (burnpack)"
        );
        model = model
            .try_load_file(&model_path)
            .map_err(|e| anyhow::anyhow!("loading burnpack {model_path}.bpk: {e}"))?;
    }

    Ok(LoadedModel { model, tokenizer })
}

/// encode_texts embeds a batch of texts with a loaded model.
///
/// The returned vector is flat: `output_dim` floats per text, in order. The
/// output dimension is taken from the model's own result rather than assumed,
/// because the encoder width (`small` or not) and the projection width
/// (EMBED_DIM, always 384) are different numbers, and slicing the flat buffer
/// by the wrong one interleaves one embedding's tail with the next one's head.
pub fn encode_texts(
    model: &EmbeddingModel,
    tokenizer: &tokenizers::Tokenizer,
    texts: &[String],
    batch_size: usize,
) -> Result<Vec<f32>> {
    // Tensors must be created on the device the model's parameters live on;
    // devices() reports it without depending on how the caller built the model.
    let device = model
        .devices()
        .into_iter()
        .next()
        .context("model has no initialized parameters")?;
    let batch_size = batch_size.max(1);
    let mut all_embs = Vec::new();
    let mut output_dim = 0usize;

    for chunk_start in (0..texts.len()).step_by(batch_size) {
        let chunk = &texts[chunk_start..(chunk_start + batch_size).min(texts.len())];
        let actual_batch = chunk.len();

        let mut all_ids: Vec<i64> = Vec::with_capacity(actual_batch * MAX_SEQ_LEN);
        let mut all_mask: Vec<bool> = Vec::with_capacity(actual_batch * MAX_SEQ_LEN);
        for text in chunk {
            let (ids, mask) = tokenize::encode(tokenizer, text);
            all_ids.extend(ids.iter().map(|&v| v as i64));
            all_mask.extend_from_slice(&mask);
        }

        let ids_tensor = Tensor::<2, Int>::from_data(
            TensorData::new(all_ids, [actual_batch, MAX_SEQ_LEN]),
            &device,
        );
        let mask_tensor = Tensor::<2, Bool>::from_data(
            TensorData::new(all_mask, [actual_batch, MAX_SEQ_LEN]),
            &device,
        );

        let embs = model.forward(ids_tensor, mask_tensor);
        let [_, dim] = embs.dims();
        output_dim = dim;
        let emb_data: Vec<f32> = embs
            .into_data()
            .try_to_vec::<f32>()
            .context("extracting embeddings")?;
        all_embs.extend(emb_data);
    }

    if output_dim == 0 {
        // Encoding no texts yields no rows and no dimension; callers that
        // need a width know it from their checkpoint, not from here.
        output_dim = crate::model::EMBED_DIM;
    }
    debug_assert_eq!(all_embs.len(), texts.len() * output_dim);

    Ok(all_embs)
}

/// embedding_rows turns the flat encode_texts buffer into one Vec per text.
pub fn embedding_rows(flat: Vec<f32>, n: usize) -> Vec<Vec<f32>> {
    if n == 0 {
        return Vec::new();
    }
    let dim = flat.len() / n;
    flat.chunks(dim).map(<[f32]>::to_vec).collect()
}
