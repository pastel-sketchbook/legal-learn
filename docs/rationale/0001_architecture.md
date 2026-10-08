## 0001 — Architecture Rationale

**Status:** Implemented  
**Date:** 2026-05-20

### Context

We need to produce high-quality Korean legal embeddings from a 306K-document
corpus (laws + precedents) for downstream similarity search. The system must:

- Run entirely on local hardware (Apple M1 Pro, 16 GB unified memory)
- Produce embeddings compatible with SQLite vec0 for the sibling `legal-ko` repo
- Enable iterative improvement without cloud dependencies
- Support flexible embedding dimensions for storage/quality tradeoffs

### Decisions

#### 1. Rust + Burn framework (not Python/PyTorch)

**Why:** The sibling repo ecosystem is Rust-native. Burn provides:
- Native Metal/wgpu backend for M1 acceleration without CUDA
- Type-safe tensor operations with compile-time dimension checking
- Single binary deployment, no Python environment management
- Composable training abstractions (Learner, SupervisedTraining)

**Tradeoff:** Smaller ecosystem than PyTorch. Fewer pretrained model loaders.
Mitigated by the distillation path (use llama.cpp for inference from pretrained
models, train only the student in Burn).

#### 2. Contrastive learning with InfoNCE (not generative/MLM)

**Why:** The task is embedding, not generation. InfoNCE directly optimizes the
metric we care about (cosine similarity between semantically related texts).
It's also batch-efficient — each batch provides B positive pairs and B*(B-1)
implicit negatives without additional sampling.

**Training pairs:**
- Precedents: 판결요지 (ruling summary) → 참조조문 (cited statute) or 사건명
- Laws: article heading → article body, law title → article heading

These are naturally co-occurring pairs where semantic relatedness is structural
rather than requiring human annotation.

#### 3. Matryoshka representation learning (not fixed-dim only)

**Why:** Computing InfoNCE at truncated prefix dimensions (384/256/128/64)
trains the model so that any prefix of the embedding vector is independently
useful. Benefits:

- Store 64-dim in vec0 for fast approximate search, 384-dim for reranking
- No separate models needed for different quality/speed tradeoffs
- Zero inference cost — just truncate at query time
- Compatible with vec0's fixed-dimension storage

**Implementation:** Average InfoNCE loss across 4 dimension levels. Each level
re-normalizes after truncation to maintain unit-norm invariant.

#### 4. Wgpu backend (not ndarray or CUDA)

**Why:** Apple M1 Pro has 16 Metal GPU cores. Wgpu maps to Metal natively,
providing 3-5x speedup over CPU ndarray for matrix operations. No NVIDIA
hardware available, so CUDA is not an option.

**Tradeoff:** Burn's wgpu backend is less mature than ndarray. Some trait
bounds require `recursion_limit = 256`. LossMetric adaptor doesn't work
with wgpu, so we drop per-epoch metric logging from SupervisedTraining.

#### 5. Distillation via llama.cpp (not fine-tuning a pretrained model in Burn)

**Why:** Burn lacks pretrained model loaders for Qwen/Gemma/etc. Rather than
implement weight loading from safetensors (complex, one-off work), we:

1. Use `llama-embedding` (llama.cpp CLI) to run a pretrained model and extract
   embeddings as teacher targets
2. Train the Burn student model with MSE loss against those targets

This gives us the knowledge of a 300M+ parameter model distilled into our
lightweight 6-layer transformer, without needing to load external weights
into Burn.

**Teacher choice:** EmbeddingGemma 2 Q8_0 — purpose-built embedding model,
768-dim output, 310MB text-backbone GGUF, runs in ~3s on M1. Teacher
embeddings are truncated from 768→384 for the student target.

**Runtime constraint:** EmbeddingGemma 2 uses the `gemma-embedding2` GGUF
architecture, supported only in llama.cpp master (not in the 0.5.0 or 0.6.0
releases — they fail with `unknown model architecture: 'gemma-embedding2'`).
`--llama-embedding-bin` lets a master build be used without replacing the
system-wide `llama-embedding`.

**Prompt format:** v2 is trained with task instruction prefixes. We apply
`task: search result | query: ` to both sides of each pair. Measured on Korean
legal pairs, this separated on-topic from off-topic better (margin +0.326)
than no prefix (+0.304) or `task: sentence similarity` (+0.181, which inflates
negatives along with positives).

**MSE-only, not MSE + in-batch contrastive:** an optional InfoNCE term over
the pair structure (`--contrastive-weight`) was tried on the 7K-teacher run
and made the student worse — MRR 0.064 → 0.023, recall@10 16% → 4% (n=200) —
with its loss pinned at chance (ln batch) for all 2190 steps. The reason is
structural: 65% of precedent pairs share their positive with another pair
(민법 제750조 alone backs 191 of them), so in-batch "negatives" are routinely
the exact text of a real positive — an objective no deterministic encoder can
win, whose gradient fights the MSE term. MSE-only distillation preserves the
teacher's separation; the contrastive term stays available behind the flag
for when positives are deduplicated per batch.

**Operational constraints:**
- Texts are truncated to 512 characters before sending to `llama-embedding`
  (the model's context window cannot handle full 4.7KB average legal documents
  concatenated across a batch)
- Default batch size of 8 texts per `llama-embedding` invocation balances
  throughput against context overflow
- Each invocation reloads the model (~1.5s fixed cost), making small batches
  acceptable for the total volume (~930 unique texts for 500 pairs)

#### 6. vec0 index population during export (not separate indexing step)

**Why:** The `content_vectors_idx` virtual table is what downstream search
queries. If we only write JSON to `content_vectors`, the vec0 index stays
empty and search doesn't work. By writing both in the same export pass:

- Single source of truth for model version
- Atomic clear+rewrite prevents stale mixed-model results
- Raw f32 bytes for vec0 (no JSON parse overhead at query time)

#### 7. BPE tokenizer trained from corpus (not reusing a pretrained tokenizer)

**Why:** Korean legal text has domain-specific vocabulary (법률, 판결요지,
조문, etc.) that general-purpose tokenizers split suboptimally. Training
a 32K-vocab BPE from the actual corpus gives better token efficiency for
the 128-token sequence length budget.

**Tradeoff:** Not compatible with pretrained model vocabularies. Acceptable
because we train from scratch (contrastive) or distill (MSE on embeddings,
not tokens).

**Corpus sampling:** BPE merge computation is O(n^2) on corpus size. Training
on the full 306K documents takes hours (observed: 2 merges in 3 minutes for
32K vocab). The tokenizer trainer samples 10K evenly-spaced documents from
the corpus, which provides sufficient vocabulary coverage while completing
in ~1-2 minutes.

### Architecture Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                     legal-ko/.qmd/data.db                   │
│  documents (306K) │ content │ content_vectors │ vec0 index  │
└────────┬──────────────────────────────────────────┬─────────┘
         │ read                                     │ write
         ▼                                          ▲
┌─────────────────┐                      ┌──────────────────┐
│   data.rs       │                      │   training.rs    │
│ precedent pairs │                      │   export()       │
│ law pairs       │                      │ JSON + vec0 f32  │
└────────┬────────┘                      └────────┬─────────┘
         │                                        │
         ▼                                        │
┌─────────────────┐    ┌───────────────┐          │
│  tokenize.rs    │    │   model.rs    │──────────┘
│ BPE 32K vocab   │───▶│ 6L transformer│
│ MAX_SEQ_LEN=128 │    │ 384-dim embed │
└─────────────────┘    └──────┬────────┘
                              │
                    ┌─────────┴─────────┐
                    │                   │
              ┌─────▼──────┐    ┌───────▼─────────┐
              │  loss.rs   │    │  distill.rs     │
              │ Matryoshka │    │ llama-embedding │
              │ InfoNCE    │    │ MSE student     │
              └────────────┘    └─────────────────┘
```

## Future Work

- **Qwen3-0.6B continued pretraining** — once Burn supports safetensors weight
  loading for Qwen architecture, or via a custom weight converter
- **Hard negative mining** — use `documents_fts` (FTS5) to find near-miss
  documents as hard negatives for contrastive training
- **Multi-collection weighting** — balance precedent vs law pairs by collection
  size or downstream task importance
- **Evaluation** — retrieval metrics (MRR, recall@k) on held-out pairs

## Training Time Estimates (M1 Pro, Wgpu/Metal, burn 0.22)

Calibrated from measured burn 0.22 runs: full model 4.4 s/step at batch 16
(7K-pair distillation, steady state), small model ~1 s/step at batch 32.

| Scenario | Per Epoch | 10 Epochs |
|----------|-----------|-----------|
| Small (2L/128d), 10K pairs | ~5 min | ~48 min |
| Full (6L/384d), 10K pairs, batch 16 | ~46 min | ~7.7 hours |
| Small, full 230K pairs | ~110 min | ~18 hours |
| Full, full 230K pairs, batch 16 | ~17.6 hours | ~7 days |

**Metal memory constraint (burn 0.22):** a training step's autodiff
intermediates (~1.2 GB at batch 16, ~2.4 GB at 32) are freed only when
the command queue drains, so the loss readback must happen every step.
Deferring it (a LOG_EVERY readback gate) wedged the full model at
batch 32 — ~68 s/step and the first readback never returned, while the
small model (working set fits) trained on happily. Batch 16 keeps the
per-step working set pool-reusable at 0.21-equivalent per-text speed;
`distill-train` defaults to 16 accordingly.

**Best quality/compute tradeoff:** 10K teacher distillation samples → full model,
10 epochs (`task distill:full`). Observed breakdown (M1 Pro, 2026-05-21, burn 0.21
batch 32 — burn 0.22 trains the same run at batch 16, see the Metal memory
constraint above):
- distill-generate: ~30 min for 10K teachers via llama-embedding
- distill-train: ~3.5h for 10 epochs (full 6L/384d, MSE loss)
- export: ~2.5h for 306K embeddings

### Baseline (small distilled, 931 samples, 5 epochs)

- MRR: 0.055 | R@1: 1% | R@5: 5.5% | R@10: 9.5% (near-random on 200 pairs,
  measured with the pre-dedupe eval — treat as historical)

### Checkpoint comparison (n=200 held-out law pairs, deduped eval, 2026-10-08)

| Checkpoint | Recipe | Anisotropy | MRR | R@10 |
|---|---|---|---|---|
| distilled-mid | 0.21, MSE-only, batch 32, 7K teachers | 0.9994 | 0.064 | 16.0% |
| distilled-full | 0.21, MSE-only, batch 32, 10K teachers | 0.9927 | 0.030 | 5.5% |
| distilled-mid2 | 0.22, MSE + contrastive@1.0, batch 16 | 1.0000 | 0.023 | 4.0% |
| distilled-mid2 | 0.22, MSE-only, batch 16 (retrain) | 0.9959 | 0.032 | 6.5% |

Random reference: MRR ≈ 0.044, R@10 = 5%. The 0.21-trained, migrated
`distilled-mid` is the best measured checkpoint and the one `export`
writes to the corpus. The 0.22 retrain at batch 16 does not reproduce it —
the untested deltas are batch size (32 was impractical under 0.22 at 68 s/step)
and subtle 0.21→0.22 numeric changes; both retrain attempts are retained in
`checkpoints/distilled-mid2/` logs. All eval slices are out-of-distribution
law pairs — no checkpoint trained on law pairs yet (teachers come from the
precedent head), so absolute numbers are low across the board.

