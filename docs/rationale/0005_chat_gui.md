# 0005 — Legal Chat GUI: in-process retrieval instead of subprocesses

## Context

The Go demo (`~/projects/golang/study/mygo-demo`) has a Legal Chat page that
retrieves Korean legal passages with the model trained here. Its engine,
`internal/legalchat`, runs everything as subprocesses — `legal-learn embed`
for query vectors, `legal-learn export-jsonl` plus the DuckDB CLI for the
top-k search — for the reasons ADR 0008 records: pure Go can link neither
Burn weights nor the sqlite-vec vec0 index, and this repo's rule is
`CGO_ENABLED=0`.

Porting that page to Rust (GPUI, `crates/chat-gui`) removes every reason for
the seam: Burn inference, rusqlite, and sqlite-vec all link in-process.

## Decision

- **New crates, workspace layout.** The root package gained `src/lib.rs` so
  `crates/chat-core` (retrieval service) and `crates/chat-gui` (GPUI app)
  link `inference`, `data`, and `model` instead of shelling out. The CLI is
  unchanged apart from importing the library.
- **No subprocesses, no DuckDB, no side index.** `ChatService::open` loads the
  checkpoint with `inference::load_model` (the same loader `export` uses, so
  queries can never drift from the corpus space). A turn extracts content
  terms from the question, takes AND-matched candidates from legal-ko's
  `documents_fts` (OR fallback when the tight set is thin), and orders them
  by true cosine against the query vector — vectors come from point lookups
  on `content_vectors`, so there is nothing to build, keep fresh, or wipe.
- **Why FTS-first.** An app-owned vec0 index was built first and worked —
  then measurement showed the trained student scores nearly everything near
  1.0 (corpus pairwise cosine min 0.9837), so unconstrained vector search
  returns confident noise (theft cases for a deposit question). Candidate
  quality is everything in that space, and the full-text index provides it;
  vectors only order within an already-topical set.
- **Unspaced compounds and generic words.** Korean questions concatenate
  words (전세보호대책), but FTS tokenizes on whitespace: the whole compound
  matched nothing and the OR fallback answered on 법령 alone — 92k
  documents, all off-topic. Zero-hit terms are now segmented against the
  exact FTS vocabulary (`temp.fts_vocab`, greedy longest match):
  전세보호대책 → 전세 + 보호대책. `generic_terms` in `retrieval.ron`
  (법령, 법률) stay in the AND query but are excluded from the OR fallback
  whenever a specific term exists.
- **Kept from the Go design:** the dim gate (stored width checked against
  `EMBED_DIM` at open, query width per turn), nearest-first dedup by hash,
  honest states (starting / ready / failed) and honest empty replies, failed
  replies kept in the conversation, and the temp-file e2e harness as an
  env-gated ignored test (`task chat:e2e`).
- **Fonts:** ZedMono Nerd Font Mono for chrome, D2Coding for content
  (questions, titles, snippets, input). Both ship in
  `crates/chat-gui/assets/fonts/` and in the bundle via
  `ATSApplicationFontsPath`; `task gui:fonts` installs them for dev runs.
- **Reading:** a passage card click toggles the whole document body inline
  (fetched by hash via `ChatService::document_text`, frontmatter dropped);
  clicks fold back through the view entity since the render closure holds no
  Context, and expanding remeasures the list without moving the viewport.
- **Licensing (MIT repo):** no GPL/AGPL anywhere in the macOS link tree
  (verified by `scripts/third-party-notices.py`, which inventories all 870
  linked crates across the workspace from `cargo tree --workspace`); OFL
  texts ship beside the bundled fonts
  (OFL condition 2), Apache/MPL texts plus the inventory and the MIT LICENSE
  travel in the bundle; the legal-ko Typst port is same-holder MIT with
  attribution. `task licenses` regenerates the inventory when Cargo.lock
  changes. Teacher-data note: v2 teachers come from Apache-2.0-licensed
  EmbeddingGemma 2; the retired v1 lineage (Gemma ToU) never ships.
- **PDF export:** per-card PDF button renders the whole document through the
  Typst pipeline ported from legal-ko's TUI (`chat-core/src/pdf.rs`, same
  converter and template, footer rebranded; system fonts cached per process)
  and saves to Downloads, confirmed in the notice line. `pdf` feature flag
  (default on), same convention as the sibling.
- **Theme:** FFE Light from `~/projects/dotfiles/ffe`, applied two ways —
  `assets/ffe-light.json` restyles the toolkit's own widgets (buttons,
  inputs, scrollbars) through the component theme, and `src/theme.rs` holds
  the same palette for the app's own surfaces, so there is one place to
  change a colour.
- **Icon:** `crates/chat-gui/assets/make-icon.py` renders the tile
  (regenerate with `task gui:icon`); `scripts/gui-bundle.sh` assembles
  `dist/LegalChat.app` (Taskfile stays a thin wrapper).

## Consequences

- One binary, no runtime prerequisites beyond the corpus and a checkpoint —
  the two binaries and flags the Go page needs are gone.
- A turn is one Metal forward pass plus one KNN query (~0.7 s measured),
  with no per-turn process spawns.
- First launch pays the index build once (minutes, on a background thread
  with stderr progress); later launches reuse the file.
- `cargo build` / `cargo test` at the root now cover all three crates;
  `task gui`, `gui:run`, `gui:bundle`, `chat:e2e` are the GUI flows.
- gpui-kit tracks the gpui-pre snapshot channel at `0.12.0` (gpui-pre
  0.3.15). Its caret requirements have broken downstream builds before, so
  bump it in lockstep and let the lockfile pin the snapshot.

## Known limits

- **Checkpoint/index pairing is by convention.** The stored vectors do not
  record which checkpoint produced them (adding that would mean a schema
  change to the sibling database), so the GUI default, the eval default, and
  the export source must agree.
- **Shipped: distilled-v2-500 (Oct 2026).** Distilled from EmbeddingGemma 2
  Q8_0 (`task: search result | query:` prefix, 768→384 re-normalized) on 931
  teacher texts. Eval n=200: MRR 0.123 (v1-mid: 0.061), recall@1 3.5%
  (0.5%), recall@10 32% (17.5%), anisotropy 0.9897 (0.9990). More 7k-teacher
  training overfit the MSE proxy (MRR decaying 0.092 → 0.030 across epochs),
  so scale is not the lever — recipe is. GUI default and `legal-learn-v1`
  namespace now serve v2-500; chat e2e holds 5/5 topicality in the new space
  with similarities at 87–91% (real spread at last).
