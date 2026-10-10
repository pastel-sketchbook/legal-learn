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
- gpui-kit is pinned exact (`=0.7.1`): it tracks the gpui-pre snapshot
  channel, whose caret requirements broke downstream builds before.

## Known limits

- **Checkpoint/index pairing is by convention.** The stored vectors do not
  record which checkpoint produced them (adding that would mean a schema
  change to the sibling database), so the GUI default, the eval default, and
  the export source must all agree: `checkpoints/distilled-mid`, which is
  also what last populated `content_vectors`. A query embedded by any other
  checkpoint lands in a different space and every similarity becomes noise —
  silently, with plausible-looking rows.
- **distilled-mid barely discriminates.** Stored vectors sit in a ~10° cone
  (pairwise cosine min 0.9837 over 200 samples); on-topic and off-topic
  queries both score ~0.999. `distilled-mid2` (Oct 8, burn-native `.bpk`)
  spreads slightly wider (0.9789 vs 0.9687 on the same two probes) but was
  never exported, so it is not the default. The e2e pins ordering stability
  and prints both probes so a better checkpoint's improvement shows up.
