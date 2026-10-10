//! Retrieval chat over the Korean legal corpus, in-process.
//!
//! This is the Rust counterpart of the Go demo's `internal/legalchat`
//! package (`~/projects/golang/study/mygo-demo`). The Go code runs the model
//! and the search as subprocesses — `legal-learn embed` plus the DuckDB CLI
//! — because pure Go can link neither Burn weights nor the sqlite-vec vec0
//! index. None of those constraints apply here, so this service links both
//! directly:
//!
//! - queries are embedded with [`legal_learn::inference`] on the checkpoint's
//!   own weights (the same loader `export` uses, so the query can never drift
//!   from the space the corpus was embedded in);
//! - candidates come from legal-ko's `documents_fts` full-text index, and are
//!   ordered by true cosine against the query vector. The FTS step is what
//!   makes replies topical: the trained student scores nearly everything
//!   near 1.0, so unconstrained vector search returns confident noise.
//!
//! Two guards from the Go design are kept, because the failure they catch is
//! silent nonsense rather than an error:
//!
//! - the stored vectors' width is checked at open against
//!   [`legal_learn::model::EMBED_DIM`] (the Go `FLOAT[384]` cast);
//! - the query vector's width is checked per turn (the Go embed-dim check),
//!   so a checkpoint/question mismatch fails loudly.

mod retrieval;
mod service;

#[cfg(feature = "pdf")]
pub mod pdf;

pub use retrieval::{RetrievalConfig, build_fts_query, content_terms, match_ranges};
pub use service::{Answer, ChatConfig, ChatService, Passage};
