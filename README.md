## legal-learn

Burn-based Rust training pipeline for learning Korean legal embeddings from
laws and precedents.

Trains a local embedding model against the indexed corpus produced by the
sibling `legal-ko` repo at `../legal-ko/.qmd/data.db`.

### Goal

- Train a local Burn model in Rust over Korean legal text
- Start with a contrastive embedding model (384-dim, Matryoshka)
- Distill knowledge from larger models via llama.cpp (EmbeddingGemma 2, Qwen3-0.6B)
- Export embeddings into SQLite vec0 index for similarity search
- Future: continued pretraining with `Qwen3-0.6B-Base`

### Current Pipeline

1. **Data extraction** — reads precedent and law documents from `data.db`; extracts
   contrastive pairs (판결요지→참조조문, article heading→body, law title→article)
2. **Tokenization** — trains/loads a BPE tokenizer from the corpus
3. **Contrastive training** — Matryoshka InfoNCE loss at 384/256/128/64 dims with
   cosine annealing LR scheduler, wgpu (Metal) backend
4. **Distillation** — generates teacher embeddings via `llama-embedding`, trains
   student model with MSE loss against teacher targets
5. **Export** — writes 384-dim vectors to `content_vectors` and `content_vectors_idx`
   (vec0) for downstream similarity search
6. **Serving** — `export-jsonl` dumps the corpus with its stored vectors as a
   self-contained JSONL, and `embed` turns stdin queries into vectors with the
   same checkpoint, which together let an external app (e.g. the Pulse desktop
   chat) run similarity search without touching this database or Burn

### Dataset

- Database: `../legal-ko/.qmd/data.db`
- Tables used: `documents`, `content`, `content_vectors`, `content_vectors_idx`
- Collections: `precedents` (판결요지 pairs), `laws` (article-level pairs)
- Scale: ~306K documents, 4 collections

### Usage

```bash
# Contrastive training (Metal-accelerated)
cargo run -- train --db ../legal-ko/.qmd/data.db

# Fast iteration with small model
cargo run -- train --db ../legal-ko/.qmd/data.db --small --limit 64 --epochs 5

# Generate teacher embeddings from EmbeddingGemma 2
cargo run -- distill-generate --db ../legal-ko/.qmd/data.db --limit 500

# Train student via distillation
cargo run -- distill-train --db ../legal-ko/.qmd/data.db

# Export embeddings (includes vec0 index)
cargo run -- export --db ../legal-ko/.qmd/data.db --checkpoint checkpoints

# Export the corpus + embeddings as JSONL for external search
cargo run -- export-jsonl --db ../legal-ko/.qmd/data.db --out legal-corpus.jsonl

# Embed queries: JSONL in ("text"), JSONL out (384-dim vector), checkpoint must
# match the one `export` wrote the stored vectors with
echo '{"text": "전세 사기 대응"}' | cargo run -- embed --checkpoint checkpoints/distilled-mid

# Inspect corpus stats
cargo run -- inspect --db ../legal-ko/.qmd/data.db --json
```

Or use Task:

```bash
task train              # Full contrastive training
task train:fast         # Small model, 64 pairs, 5 epochs
task distill:generate   # Teacher embedding generation (full corpus)
task distill:generate:fast  # Teacher generation, --limit 500
task distill:train      # Distillation training (full model, 10 epochs)
task distill:train:fast # Distillation, small model, 5 epochs
task distill            # Full pipeline (generate + train)
task export             # Write embeddings to database
task export:jsonl       # Corpus + embeddings as JSONL for external search
task embed              # Embed stdin queries with the trained checkpoint
task migrate:mpk        # Convert legacy burn 0.21 .mpk checkpoints to safetensors
task inspect            # Corpus statistics
task gui                # Legal Chat GUI (debug build)
task gui:run            # Legal Chat GUI (release binary)
task gui:bundle         # Package dist/LegalChat.app (icon + fonts)
task chat:e2e           # End-to-end chat turn against the real corpus
```

### Legal Chat GUI

A native retrieval chat over the corpus (`crates/chat-gui`, GPUI) — the Rust
port of the Go demo's Legal Chat page. Each turn extracts content terms from
the question, takes the documents matching all of them from legal-ko's
full-text index, and answers with the nearest passages by cosine against the
trained checkpoint — all in-process: no subprocesses, no DuckDB, no index to
build. When the corpus has nothing on the question, the reply is honestly
empty rather than five strangers.

```bash
task gui                # debug window
task gui:run            # release window
task gui:bundle         # dist/LegalChat.app with icon and bundled fonts
```

Chrome renders in ZedMono Nerd Font Mono, content (questions, titles,
snippets, input) in D2Coding — both ship in `crates/chat-gui/assets/fonts/`
and in the bundle; `task gui:fonts` installs them for dev runs. See
`docs/rationale/0005_chat_gui.md`.

### Architecture

```
src/
  main.rs      — CLI entry point (inspect, train, export, export-jsonl, embed, distill-generate, distill-train, eval)
  data.rs      — SQLite loading; precedent + law pair extraction; JSONL passage export
  dataset.rs   — Burn dataset + batch collation for contrastive training
  distill.rs   — llama.cpp teacher generation + MSE distillation training
  embed.rs     — stdin→stdout embedding service over a trained checkpoint
  eval.rs      — held-out retrieval evaluation (MRR, recall@k)
  inference.rs — shared checkpoint/tokenizer loading and batch encoding
  loss.rs      — Matryoshka InfoNCE loss (384/256/128/64 dim levels)
  model.rs     — Transformer encoder embedding model (384 dims, L2-normalized)
  tokenize.rs  — BPE tokenizer training/loading and fixed-length encoding
  training.rs  — Burn training loop, checkpointing, vec0 export
crates/
  chat-core/   — ChatService: in-process embed + vec0 KNN, app-owned index
  chat-gui/    — GPUI chat app (conversation, passage cards, input, states)
```

### Hardware

Tested on Apple M1 Pro (16 GB). Backend: `burn::backend::Wgpu` (Metal 4).

### Notes

- Backend: wgpu for Metal GPU acceleration (previously ndarray)
- Optimizer: Adam with cosine annealing (optional linear warmup)
- Distillation teacher: EmbeddingGemma 2 Q8_0 via llama-embedding (768→384 with
  re-normalization; the `task: search result | query:` prefix is applied)
- `llama-embedding` must support `gemma-embedding2`, which is **master-only** —
  absent from llama.cpp 0.5.0 and 0.6.0. Build from
  `github.com/ggml-org/llama.cpp` and pass it via `--llama-embedding-bin`.
- vec0 index: populated during export with raw f32 little-endian bytes
- Treat `../legal-ko/.qmd/data.db` as an external dependency owned by the sibling repo

### License

MIT — see [LICENSE](LICENSE).

