---
description: Rust project conventions for legal-learn.
globs: "*.rs, Cargo.toml, Cargo.lock, Taskfile.yml"
alwaysApply: true
---

# Rust — legal-learn

Burn-based Rust training project for learning Korean laws and precedents from
the indexed corpus in `../legal-ko/.qmd/data.db`.
Use `cargo` for build/test/lint tasks and `task` for the common training flows.

## Repo Goal

- Train a local model in Rust with Burn against the Korean legal corpus staged by
  the sibling `legal-ko` repo.
- The current codebase trains a 384-dim embedding model and can export learned
  embeddings back into the SQLite corpus.
- Preferred first local model target for future continued-pretraining work:
  `Qwen3-0.6B-Base`, sized realistically for local iteration before moving up.

## Dataset

- Primary dataset: `../legal-ko/.qmd/data.db`
- SQLite tables currently used by this repo: `documents`, `content`,
  `content_vectors`
- Current training pairs come from precedent documents:
  `anchor = 판결요지`, `positive = 참조조문`, with fallback to `사건명`

## Build & Run

- `cargo build` to compile the workspace (CLI plus chat crates).
- `cargo build --release` to build the release binaries.
- `cargo test` to run tests (`chat:e2e` needs the real corpus; see below).
- `cargo clippy -- -D warnings` for lints.
- `cargo fmt --all` to format code.
- `cargo run -- train --db ../legal-ko/.qmd/data.db` to train on the local corpus.
- `cargo run -- export --db ../legal-ko/.qmd/data.db --checkpoint checkpoints` to
  write embeddings back into the corpus.
- `task train` to run the default training flow.
- `task export` to export embeddings from the default checkpoint directory.
- `task gui` to run the Legal Chat GUI (debug); `task gui:run` for release.
- `task gui:bundle` to package `dist/LegalChat.app` (icon + fonts included).
- `task chat:e2e` for an end-to-end chat turn against the real corpus and
  checkpoint (builds the app index on first run; needs `../legal-ko/.qmd/data.db`).

## Architecture

```
src/
  lib.rs       — library root: data, inference, model, training, …
  main.rs      — CLI entry point (thin wrapper over the library)
crates/
  chat-core/   — retrieval service: FTS candidates + cosine ranking over the
                 live corpus (no side index), unit + env-gated e2e tests
  chat-gui/    — GPUI chat app (main: boot, state: turns, views: render,
                 theme: FFE palette + fonts); assets/ (icon, fonts, RON),
                 bundle/ (Info.plist)
scripts/
  gui-bundle.sh — assembles dist/LegalChat.app (Taskfile stays a thin wrapper)

Core modules (src/): data, dataset, distill, embed, eval, inference, loss,
model, tokenize, training — see docs/rationale/0001_architecture.md.
```

## Training Design

- Backend: burn 0.22 with `wgpu` (Metal on macOS); devices selected at runtime
  via `Device::wgpu(..)`, autodiff via `device.autodiff()` — no more `B: Backend`
  generics. Legacy burn 0.21 `.mpk` checkpoints must be migrated to
  safetensors via `tools/migrate-mpk` before the 0.22 binary can load them.
- Tokenizer: train or reuse a local BPE tokenizer saved under the checkpoint
  output directory.
- Model: small transformer encoder with mean pooling and L2-normalized output.
- Objective: contrastive InfoNCE over legal precedent-derived text pairs.
- Export path: writes JSON-encoded 384-dim vectors into `content_vectors` under a
  repo-owned model name.

## Conventions

- Use `anyhow::Result` for fallible functions.
- Use `tracing` instead of `println!` / `eprintln!`.
- Keep changes small and local unless a broader refactor is clearly needed.
- Prefer Burn-native implementations for model, training, checkpointing, and
  tensor operations.
- Treat `../legal-ko/.qmd/data.db` as an external dataset dependency; do not
  mutate its schema unless explicitly asked.
