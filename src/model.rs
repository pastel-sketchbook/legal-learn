use burn::nn::transformer::{
    TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput,
};
use burn::nn::{Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::train::RegressionOutput;
use burn::train::{InferenceStep, TrainOutput, TrainStep};

use crate::dataset::TrainingBatch;
use crate::loss;

/// Embedding dimension — must match legal-ko's vec0 index (384).
pub const EMBED_DIM: usize = 384;

/// Temperature for InfoNCE loss.
pub const TAU: f64 = 0.07;

/// Small transformer encoder for sentence embeddings.
#[derive(Module, Debug)]
pub struct EmbeddingModel {
    token_embedding: Embedding,
    position_embedding: Embedding,
    encoder: TransformerEncoder,
    norm: LayerNorm,
    projection: Linear,
}

#[derive(Config, Debug)]
pub struct EmbeddingModelConfig {
    #[config(default = 32000)]
    pub vocab_size: usize,
    #[config(default = 512)]
    pub max_seq_len: usize,
    #[config(default = 384)]
    pub d_model: usize,
    #[config(default = 6)]
    pub n_layers: usize,
    #[config(default = 6)]
    pub n_heads: usize,
    #[config(default = 1536)]
    pub d_ff: usize,
    #[config(default = 0.1)]
    pub dropout: f64,
}

impl EmbeddingModelConfig {
    pub fn init(&self, device: &Device) -> EmbeddingModel {
        let token_embedding = EmbeddingConfig::new(self.vocab_size, self.d_model).init(device);
        let position_embedding = EmbeddingConfig::new(self.max_seq_len, self.d_model).init(device);

        let encoder =
            TransformerEncoderConfig::new(self.d_model, self.d_ff, self.n_heads, self.n_layers)
                .with_dropout(self.dropout)
                .init(device);

        let norm = LayerNormConfig::new(self.d_model).init(device);
        let projection = LinearConfig::new(self.d_model, EMBED_DIM).init(device);

        EmbeddingModel {
            token_embedding,
            position_embedding,
            encoder,
            norm,
            projection,
        }
    }
}

impl EmbeddingModel {
    /// Forward pass: token IDs → 384-dim normalized embedding.
    pub fn forward(&self, input: Tensor<2, Int>, mask: Tensor<2, Bool>) -> Tensor<2> {
        let [batch, seq_len] = input.dims();
        let device = input.device();

        let tok_emb = self.token_embedding.forward(input);
        let positions = Tensor::<1, Int>::arange(0..seq_len as i64, &device)
            .unsqueeze::<2>()
            .expand([batch, seq_len]);
        let pos_emb = self.position_embedding.forward(positions);
        let hidden = tok_emb + pos_emb;

        let encoder_input = TransformerEncoderInput::new(hidden).mask_pad(mask.clone());
        let encoded = self.encoder.forward(encoder_input);
        let [_, _, d_model] = encoded.dims();

        let mask_f: Tensor<3> = mask
            .float()
            .unsqueeze_dim::<3>(2)
            .expand([batch, seq_len, d_model]);
        let summed: Tensor<2> = (encoded * mask_f.clone()).sum_dim(1).squeeze_dim::<2>(1);
        let counts: Tensor<2> = mask_f.sum_dim(1).squeeze_dim::<2>(1).clamp_min(1e-9);
        let pooled = summed / counts;

        let normed = self.norm.forward(pooled);
        let projected = self.projection.forward(normed);

        let norms: Tensor<2> = projected
            .clone()
            .powf_scalar(2.0)
            .sum_dim(1)
            .sqrt()
            .clamp_min(1e-9);
        projected / norms
    }

    /// Forward pass for a contrastive pair, returning the loss.
    pub fn forward_pair(&self, batch: TrainingBatch) -> Tensor<1> {
        let anchor_emb = self.forward(batch.anchor_ids, batch.anchor_mask);
        let positive_emb = self.forward(batch.positive_ids, batch.positive_mask);
        loss::matryoshka_loss(&anchor_emb, &positive_emb, TAU)
    }
}

// --- TrainStep ---

impl TrainStep for EmbeddingModel {
    type Input = TrainingBatch;
    type Output = RegressionOutput;

    fn step(&self, batch: Self::Input) -> TrainOutput<Self::Output> {
        let loss = self.forward_pair(batch);
        let grads = loss.backward();
        let output = RegressionOutput::new(
            loss.clone().detach(),
            loss.clone().detach().unsqueeze(),
            loss.detach().unsqueeze(),
        );
        TrainOutput::new(self, grads, output)
    }
}

// --- InferenceStep ---

impl InferenceStep for EmbeddingModel {
    type Input = TrainingBatch;
    type Output = RegressionOutput;

    fn step(&self, batch: Self::Input) -> Self::Output {
        let loss = self.forward_pair(batch).detach();
        RegressionOutput::new(loss.clone(), loss.clone().unsqueeze(), loss.unsqueeze())
    }
}
