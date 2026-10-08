use anyhow::{Result, ensure};

// `ensure` is used unqualified below; the macro is imported rather than
// written as anyhow::ensure! so the failure-path reads like a statement.

use std::collections::HashSet;

use crate::data;
use crate::inference;

/// Evaluate retrieval quality using held-out text pairs.
/// Reports MRR and recall@1/5/10.
pub fn evaluate(db_path: &str, checkpoint_dir: &str, small: bool, n: usize) -> Result<()> {
    // Load tokenizer and model
    let loaded = inference::load_model(checkpoint_dir, small)?;

    // Load pairs and walk back from the end to collect N pairs with distinct
    // anchor texts — the tail is not seen by distillation training (teachers
    // are generated from the head), and identical anchors are dropped: a
    // query identical to another query cannot rank its own positive above
    // the other's (e.g. one statute title paired with 25 article headings),
    // so those rows would cap MRR for reasons no model can fix.
    let pairs = data::load_pairs(db_path)?;
    let mut eval_pairs: Vec<&data::TextPair> = Vec::with_capacity(n);
    let mut seen_anchors: HashSet<&str> = HashSet::with_capacity(n);
    for pair in pairs.iter().rev() {
        if seen_anchors.insert(pair.anchor.as_str()) {
            eval_pairs.push(pair);
            if eval_pairs.len() >= n {
                break;
            }
        }
    }
    eval_pairs.reverse();
    let eval_n = eval_pairs.len();
    tracing::info!(
        eval_n,
        total_pairs = pairs.len(),
        "evaluating on held-out pairs"
    );

    // Encode all anchors and positives in batches. The model's output width
    // is read from the encoded buffer itself: the projection is EMBED_DIM
    // (384) for both the small and the full config, so slicing by the
    // encoder width for a small model would interleave rows.
    let batch_size = 64;
    let anchor_flat = inference::encode_texts(
        &loaded.model,
        &loaded.tokenizer,
        &eval_pairs
            .iter()
            .map(|p| p.anchor.clone())
            .collect::<Vec<_>>(),
        batch_size,
    )?;
    let positive_flat = inference::encode_texts(
        &loaded.model,
        &loaded.tokenizer,
        &eval_pairs
            .iter()
            .map(|p| p.positive.clone())
            .collect::<Vec<_>>(),
        batch_size,
    )?;
    let anchor_embs = inference::embedding_rows(anchor_flat, eval_n);
    let positive_embs = inference::embedding_rows(positive_flat, eval_n);
    let dim = anchor_embs.first().map(Vec::len).unwrap_or(0);
    ensure!(dim > 0, "no eval pairs to encode");

    // Collapse diagnostic: with unit vectors, ||mean(positives)|| is the
    // share of a typical vector's direction explained by the corpus mean.
    // 1.0 = fully collapsed (ranking is arbitrary); the EmbeddingGemma-2
    // teacher measures ~0.82 on this corpus, so anything near that is healthy
    // and anything near 1.0 means the space collapsed.
    let mut mean = vec![0.0f64; dim];
    for p in &positive_embs {
        for (i, x) in p.iter().enumerate() {
            mean[i] += f64::from(*x);
        }
    }
    let anisotropy: f64 = mean
        .iter()
        .map(|x| x / eval_n as f64)
        .map(|x| x * x)
        .sum::<f64>()
        .sqrt();
    tracing::info!(
        anisotropy = format!("{anisotropy:.4}"),
        "mean-direction share of embeddings"
    );

    // Compute cosine similarity matrix [eval_n x eval_n]
    // anchor_embs and positive_embs are already L2-normalized by the model
    let mut mrr_sum = 0.0f64;
    let mut recall_at_1 = 0usize;
    let mut recall_at_5 = 0usize;
    let mut recall_at_10 = 0usize;

    for (i, anchor) in anchor_embs.iter().enumerate() {
        // Compute similarities of anchor[i] to all positives
        let mut sims: Vec<(usize, f32)> = (0..eval_n)
            .map(|j| {
                let dot: f32 = anchor
                    .iter()
                    .zip(&positive_embs[j])
                    .map(|(a, b)| a * b)
                    .sum();
                (j, dot)
            })
            .collect();
        // L2-normalized embeddings have no NaN, so partial_cmp always succeeds
        sims.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .expect("no NaN in L2-normalized cosine sim")
        });

        // i is always in 0..eval_n, so it must appear in sims
        let rank = sims
            .iter()
            .position(|(j, _)| *j == i)
            .expect("query index must exist in sims")
            + 1;
        mrr_sum += 1.0 / rank as f64;
        if rank <= 1 {
            recall_at_1 += 1;
        }
        if rank <= 5 {
            recall_at_5 += 1;
        }
        if rank <= 10 {
            recall_at_10 += 1;
        }
    }

    let mrr = mrr_sum / eval_n as f64;
    let r1 = recall_at_1 as f64 / eval_n as f64;
    let r5 = recall_at_5 as f64 / eval_n as f64;
    let r10 = recall_at_10 as f64 / eval_n as f64;

    tracing::info!(
        n = eval_n,
        mrr = format!("{mrr:.4}"),
        recall_at_1 = format!("{r1:.4} ({recall_at_1}/{eval_n})"),
        recall_at_5 = format!("{r5:.4} ({recall_at_5}/{eval_n})"),
        recall_at_10 = format!("{r10:.4} ({recall_at_10}/{eval_n})"),
        "retrieval evaluation complete"
    );

    Ok(())
}
