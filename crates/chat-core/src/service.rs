use std::collections::HashSet;

use anyhow::{Context, Result};
use rusqlite::{OpenFlags, OptionalExtension};

use legal_learn::{data, inference, model::EMBED_DIM};

use crate::retrieval::{self, RetrievalConfig};

/// Config is where the chat finds its moving parts.
///
/// `db_path` is legal-ko's corpus database, opened read-only: this crate
/// never writes to the sibling repo's file. `checkpoint_dir` must hold the
/// weights whose vectors the corpus stores — a query embedded by any other
/// checkpoint lands in a different space and every similarity becomes noise.
#[derive(Debug, Clone)]
pub struct ChatConfig {
    /// legal-ko corpus database (`../legal-ko/.qmd/data.db`).
    pub db_path: String,
    /// Checkpoint directory holding `tokenizer.json` plus the model record.
    pub checkpoint_dir: String,
    /// Whether the checkpoint holds the small model config.
    pub small: bool,
    /// Vector namespace in `content_vectors` (`"legal-learn-v1"`).
    pub model_name: String,
    /// RON file with stopwords/particles, loaded once at open. `None` uses
    /// the copy compiled into the binary; pass a path to tune matching
    /// without rebuilding.
    pub retrieval_config: Option<String>,
    /// Passages per reply.
    pub top_k: usize,
}

impl ChatConfig {
    fn with_defaults(mut self) -> Self {
        if self.model_name.is_empty() {
            self.model_name = "legal-learn-v1".to_string();
        }
        if self.top_k == 0 {
            self.top_k = 5;
        }
        self
    }
}

/// Passage is one result of a turn: a legal document, the part of it worth
/// reading, and how close the model put it to the question.
#[derive(Debug, Clone)]
pub struct Passage {
    /// Content hash: the key back to the whole document (`document_text`).
    pub hash: String,
    pub collection: String,
    pub path: String,
    pub title: String,
    pub snippet: String,
    /// Cosine similarity in [-1, 1].
    pub similarity: f64,
}

/// Answer is one completed turn of the chat.
#[derive(Debug, Clone)]
pub struct Answer {
    pub query: String,
    /// Content terms the turn matched on: what the GUI highlights.
    pub terms: Vec<String>,
    pub passages: Vec<Passage>,
}

/// ChatService runs the chat: FTS candidates first, vectors to order them.
///
/// A turn is: extract content terms from the question, take the documents
/// matching all of them from `documents_fts` (prefix-matched, so attached
/// particles don't matter), rank those candidates by cosine against the
/// query vector, and return the top-k with their snippets. The FTS step is
/// what makes replies topical: the trained student scores everything near
/// 1.0 (its whole corpus sits in a ~10° cone), so unconstrained vector
/// search returns confident noise. When the corpus has nothing on the
/// question, the reply is honestly empty rather than five strangers.
///
/// The model is loaded once at open. Share between threads behind a `Mutex`
/// — `ask` takes `&self`, and turns serialize on the lock the way they
/// would on the GPU anyway.
pub struct ChatService {
    cfg: ChatConfig,
    conn: rusqlite::Connection,
    loaded: inference::LoadedModel,
    retrieval: RetrievalConfig,
}

impl ChatService {
    /// Open the corpus and load the checkpoint, verifying the two belong
    /// together before any question is answered by noise.
    pub fn open(cfg: ChatConfig) -> Result<Self> {
        let cfg = cfg.with_defaults();

        let conn =
            rusqlite::Connection::open_with_flags(&cfg.db_path, OpenFlags::SQLITE_OPEN_READ_ONLY)
                .with_context(|| format!("opening corpus database: {}", cfg.db_path))?;

        // Width gate on the stored vectors (the Go FLOAT[384] cast): a corpus
        // embedded by another model generation fails here, not at query time.
        let embedding_json: String = conn
            .query_row(
                "SELECT embedding FROM content_vectors
                 WHERE model = ?1 AND seq = 0 AND pos = 0 LIMIT 1",
                [&cfg.model_name],
                |row| row.get(0),
            )
            .with_context(|| {
                format!(
                    "reading stored vectors for model '{}' (run `export` first?)",
                    cfg.model_name
                )
            })?;
        let stored: Vec<f32> =
            serde_json::from_str(&embedding_json).context("parsing a stored vector")?;
        if stored.len() != EMBED_DIM {
            anyhow::bail!(
                "stored vectors are {}-dim but the model emits {EMBED_DIM}-dim; \
                 the index belongs to another model generation",
                stored.len()
            );
        }

        let loaded = inference::load_model(&cfg.checkpoint_dir, cfg.small)?;

        let retrieval = match &cfg.retrieval_config {
            Some(path) => RetrievalConfig::load(path)?,
            None => RetrievalConfig::embedded()?,
        };

        tracing::info!(
            model = %cfg.model_name,
            checkpoint = %cfg.checkpoint_dir,
            stopwords = retrieval.stopwords.len(),
            "chat service ready"
        );
        Ok(Self {
            cfg,
            conn,
            loaded,
            retrieval,
        })
    }

    /// What the header shows: the model and its width.
    pub fn model_label(&self) -> String {
        format!("{} · {EMBED_DIM}-dim", self.cfg.model_name)
    }

    /// Run one turn: FTS candidates, ranked by the query vector.
    pub fn ask(&self, query: &str) -> Result<Answer> {
        let query = query.trim();
        if query.is_empty() {
            anyhow::bail!("no question asked");
        }
        let terms = retrieval::content_terms(query, &self.retrieval);
        if terms.is_empty() {
            // Nothing to search for (greetings, bare particles): an empty
            // reply rather than five strangers.
            return Ok(Answer {
                query: query.to_string(),
                terms: Vec::new(),
                passages: Vec::new(),
            });
        }

        let flat = inference::encode_texts(
            &self.loaded.model,
            &self.loaded.tokenizer,
            &[query.to_string()],
            1,
        )?;
        if flat.len() != EMBED_DIM {
            anyhow::bail!(
                "the model returned a {}-dim vector; the index holds {EMBED_DIM}-dim",
                flat.len()
            );
        }

        let passages = self.search(&flat, &terms, self.cfg.top_k)?;
        tracing::info!(
            query = %query,
            terms = ?terms,
            passages = passages.len(),
            "answered turn"
        );
        Ok(Answer {
            query: query.to_string(),
            terms,
            passages,
        })
    }

    /// Rank FTS candidates by fusing BM25 order with cosine order (RRF).
    ///
    /// AND-first: documents matching every term are the tight topical set,
    /// and the OR query only fills the shortfall below `k` — an unbounded OR
    /// flood lets vector noise outvote BM25 (measured: with 500 candidates
    /// the noise branch's range swamps the signal gap). Both lists arrive
    /// BM25-ordered.
    ///
    /// The fusion itself is spread-gated: with a collapsed embedding space
    /// every cosine sits near 1.0 and the vector order is float dust, so
    /// below a 0.02 spread the BM25 order stands unmodified; a
    /// discriminating checkpoint widens the spread and earns its RRF weight
    /// through the same code path. Metadata is read only for the final top-k.
    fn search(&self, query_vec: &[f32], terms: &[String], k: usize) -> Result<Vec<Passage>> {
        const FETCH: usize = 500;

        let mut candidates = self.fts_hashes(&retrieval::build_fts_query(terms, false), FETCH)?;
        if self.vectors_for(&candidates)?.len() < k {
            let mut seen: HashSet<String> = candidates.iter().cloned().collect();
            for hash in self.fts_hashes(&retrieval::build_fts_query(terms, true), FETCH)? {
                if seen.insert(hash.clone()) {
                    candidates.push(hash);
                }
                if candidates.len() >= FETCH {
                    break;
                }
            }
        }

        let vectors = self.vectors_for(&candidates)?;
        tracing::info!(
            terms = terms.len(),
            candidates = candidates.len(),
            with_vectors = vectors.len(),
            "ranked candidates"
        );
        let cosines: Vec<f64> = vectors.iter().map(|(_, v)| cosine(query_vec, v)).collect();
        let ordered: Vec<usize> = fused_order(&cosines);

        let mut passages = Vec::new();
        for i in ordered.into_iter().take(k) {
            let (hash, _) = &vectors[i];
            let Some((collection, path, title, doc)) = self.passage_meta(hash)? else {
                continue;
            };
            passages.push(Passage {
                hash: hash.clone(),
                snippet: data::snippet_of(&collection, &doc),
                collection,
                path,
                title,
                similarity: cosines[i],
            });
        }
        Ok(passages)
    }

    /// Candidate document hashes from the full-text index, BM25-best first.
    ///
    /// The ordering is load-bearing: it is half of the fused ranking, and
    /// the only half that works when the embedding space is collapsed.
    fn fts_hashes(&self, fts_query: &str, limit: usize) -> Result<Vec<String>> {
        if fts_query.trim().is_empty() {
            return Ok(Vec::new());
        }
        let mut stmt = self
            .conn
            .prepare(
                "SELECT d.hash FROM documents_fts
                 JOIN documents d ON documents_fts.rowid = d.id
                 WHERE documents_fts MATCH ?1 AND d.active = 1
                 ORDER BY rank LIMIT ?2",
            )
            .context("preparing FTS query")?;
        let hashes: Vec<String> = stmt
            .query_map(rusqlite::params![fts_query, limit as i64], |row| row.get(0))
            .context("running FTS query")?
            .filter_map(Result::ok)
            .collect();
        Ok(hashes)
    }

    /// Stored vectors for candidate hashes under this model namespace.
    ///
    /// Point lookups by primary key: a few hundred at most per turn, so no
    /// side index is needed. Rows that fail to parse are skipped with a
    /// warning rather than failing the turn.
    fn vectors_for(&self, hashes: &[String]) -> Result<Vec<(String, Vec<f32>)>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT embedding FROM content_vectors
                 WHERE hash = ?1 AND model = ?2 AND seq = 0 AND pos = 0",
            )
            .context("preparing vector lookup")?;
        let mut out = Vec::with_capacity(hashes.len());
        for hash in hashes {
            let json: Option<String> = stmt
                .query_row(rusqlite::params![hash, self.cfg.model_name], |row| {
                    row.get(0)
                })
                .optional()
                .with_context(|| format!("looking up vector for {hash}"))?;
            let Some(json) = json else { continue };
            match serde_json::from_str::<Vec<f32>>(&json) {
                Ok(vector) if vector.len() == EMBED_DIM => out.push((hash.clone(), vector)),
                Ok(vector) => tracing::warn!(
                    hash = %hash,
                    dims = vector.len(),
                    "skipping wrong-width stored vector"
                ),
                Err(e) => tracing::warn!(hash = %hash, error = %e, "skipping unparsable vector"),
            }
        }
        Ok(out)
    }

    /// Render one passage to a styled PDF: title page header plus the whole
    /// document body, through the Typst pipeline ported from legal-ko.
    /// Returns the filename stem and the PDF bytes; the caller decides where
    /// the file lands.
    #[cfg(feature = "pdf")]
    pub fn render_passage_pdf(&self, hash: &str) -> Result<(String, Vec<u8>)> {
        let Some((collection, _path, title, doc)) = self.passage_meta(hash)? else {
            anyhow::bail!("no active passage for {hash}");
        };
        let doc_type = match collection.as_str() {
            "precedents" => "precedent",
            "laws" => "law",
            "ordinances" => "ordinance",
            "admrules" => "admrule",
            _ => "admrule",
        };
        let body = data::body_after_frontmatter(&doc);
        let pdf = crate::pdf::render_pdf(doc_type, &title, &body, &[])?;
        Ok((file_stem(&title), pdf))
    }

    /// Whole document body for one hash, frontmatter dropped: what the
    /// reading view shows when a passage is opened. A point lookup by
    /// primary key, fast enough to run on the UI thread on click.
    pub fn document_text(&self, hash: &str) -> Result<String> {
        let doc: String = self
            .conn
            .query_row("SELECT doc FROM content WHERE hash = ?1", [hash], |row| {
                row.get(0)
            })
            .with_context(|| format!("reading document {hash}"))?;
        Ok(data::body_after_frontmatter(&doc))
    }

    /// Title, path and body for one candidate, or `None` when the document
    /// is gone or deactivated since the FTS match.
    fn passage_meta(&self, hash: &str) -> Result<Option<(String, String, String, String)>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT d.collection, d.path, d.title, c.doc
                 FROM documents d
                 JOIN content c ON c.hash = d.hash
                 WHERE d.hash = ?1 AND d.active = 1",
            )
            .context("preparing passage lookup")?;
        let found: Option<(String, String, String, String)> = stmt
            .query_row([hash], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
            })
            .optional()
            .context("looking up a passage")?;
        Ok(found)
    }
}

/// Reciprocal Rank Fusion of the FTS rank and the vector rank (k=60, the
/// same constant legal-ko fuses its hybrid branches with).
fn rrf_score(fts_rank: usize, vec_rank: usize) -> f64 {
    const K: f64 = 60.0;
    1.0 / (K + fts_rank as f64) + 1.0 / (K + vec_rank as f64)
}

/// Order candidate indices from cosine scores: RRF of BM25 position with
/// cosine position, gated on spread.
///
/// `cosines[i]` parallels the BM25-ordered candidate list, so index `i` IS
/// the FTS rank. Below a 0.02 spread the vectors carry no information (every
/// score is float dust around 1.0) and the BM25 order stands; above it, RRF
/// lets a discriminating space reorder.
fn fused_order(cosines: &[f64]) -> Vec<usize> {
    const SPREAD_FLOOR: f64 = 0.02;
    if cosines.is_empty() {
        return Vec::new();
    }
    let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &c in cosines {
        min = min.min(c);
        max = max.max(c);
    }
    if max - min < SPREAD_FLOOR {
        return (0..cosines.len()).collect();
    }
    let mut by_vec: Vec<usize> = (0..cosines.len()).collect();
    by_vec.sort_by(|&a, &b| {
        cosines[b]
            .partial_cmp(&cosines[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut vec_rank = vec![0usize; cosines.len()];
    for (rank, &i) in by_vec.iter().enumerate() {
        vec_rank[i] = rank;
    }
    let mut fused: Vec<(usize, f64)> = (0..cosines.len())
        .map(|i| (i, rrf_score(i, vec_rank[i])))
        .collect();
    fused.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    fused.into_iter().map(|(i, _)| i).collect()
}

/// Filename stem from a document title: Hangul and alphanumerics survive,
/// path separators and control characters become underscores, capped so the
/// name plus ".pdf" stays well under filesystem limits.
#[cfg(feature = "pdf")]
fn file_stem(title: &str) -> String {
    let mut stem: String = title
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '_' || c == '-' || c == ' ' || c == '(' || c == ')' {
                c
            } else {
                '_'
            }
        })
        .collect();
    stem = stem.split_whitespace().collect::<Vec<_>>().join(" ");
    while stem.len() > 80 {
        stem.pop();
    }
    let stem = stem.trim().to_string();
    if stem.is_empty() {
        "passage".to_string()
    } else {
        stem
    }
}

/// True cosine similarity in [-1, 1].
///
/// Both sides of this pipeline are L2-normalized, but the norms are
/// measured rather than assumed: a corrupt or foreign vector must skew one
/// score, not silently rescale every ranking.
fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b.iter()) {
        let (x, y) = (*x as f64, *y as f64);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na <= 0.0 || nb <= 0.0 {
        return 0.0;
    }
    (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_fill_top_k_and_model() {
        let cfg = ChatConfig {
            db_path: String::new(),
            checkpoint_dir: String::new(),
            small: false,
            model_name: String::new(),
            retrieval_config: None,
            top_k: 0,
        }
        .with_defaults();
        assert_eq!(cfg.model_name, "legal-learn-v1");
        assert_eq!(cfg.top_k, 5);
    }

    #[test]
    fn fused_order_keeps_bm25_when_collapsed() {
        // Spread 0.001: float dust — BM25 order stands.
        let cosines = vec![0.9987, 0.9989, 0.9988, 0.9990, 0.9986];
        assert_eq!(fused_order(&cosines), vec![0, 1, 2, 3, 4]);
        assert!(fused_order(&[]).is_empty());
    }

    #[test]
    fn fused_order_fuses_when_spread() {
        // Spread 0.5: vectors reorder — best cosine (index 4, worst BM25)
        // must surface near the top through RRF.
        let cosines = vec![0.5, 0.55, 0.6, 0.65, 0.99];
        let order = fused_order(&cosines);
        assert!(order.iter().position(|&i| i == 4).unwrap() <= 1);
    }

    #[test]
    fn rrf_prefers_agreement() {
        // Top of both lists beats top of one.
        assert!(rrf_score(0, 0) > rrf_score(0, 100));
        // ...which beats top of neither.
        assert!(rrf_score(0, 100) > rrf_score(100, 100));
        // Symmetric in its arguments.
        assert_eq!(rrf_score(3, 7), rrf_score(7, 3));
    }

    #[test]
    fn cosine_is_true_cosine() {
        let a = vec![1.0, 0.0];
        let b = vec![0.0, 1.0];
        assert!((cosine(&a, &b) - 0.0).abs() < 1e-9);
        // Non-unit inputs still score correctly.
        let c = vec![3.0, 0.0];
        assert!((cosine(&a, &c) - 1.0).abs() < 1e-9);
        assert_eq!(cosine(&a, &[]), 0.0);
    }

    /// The GUI shares the service across threads behind a `Mutex`, so this
    /// must hold — as a compile assertion, not a runtime hope.
    #[test]
    fn service_is_send() {
        fn assert_send<T: Send>() {}
        assert_send::<ChatService>();
    }

    /// Opening a database with no vectors under the model must fail, not
    /// answer from another model's space.
    #[test]
    fn open_refuses_empty_model_namespace() {
        let dir = std::env::temp_dir().join("chat-core-test-empty");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let db = dir.join("empty.db");

        let conn = rusqlite::Connection::open(&db).unwrap();
        conn.execute_batch(
            "CREATE TABLE content_vectors
               (hash TEXT, seq INTEGER, pos INTEGER, model TEXT,
                embedding TEXT, embedded_at TEXT)",
        )
        .unwrap();
        drop(conn);

        let err = ChatService::open(ChatConfig {
            db_path: db.to_str().unwrap().to_string(),
            checkpoint_dir: dir.to_str().unwrap().to_string(),
            small: true,
            model_name: "legal-learn-v1".to_string(),
            retrieval_config: None,
            top_k: 5,
        })
        .map(|_| ())
        .unwrap_err();
        assert!(err.to_string().contains("run `export` first?"), "{err}");
    }

    /// End-to-end turn against the real corpus and a real checkpoint — the
    /// equivalent of the Go demo's `legalchat-e2e`. Ignored by default: it
    /// needs the 32 GB sibling database and a trained checkpoint, so it runs
    /// only where both exist:
    ///
    /// ```sh
    /// LEGAL_LEARN_DB=../legal-ko/.qmd/data.db \
    /// LEGAL_LEARN_CHECKPOINT=checkpoints/distilled-mid \
    /// cargo test -p chat-core -- --ignored
    /// ```
    #[test]
    #[ignore]
    fn e2e_ask_real_corpus() {
        let db = std::env::var("LEGAL_LEARN_DB").expect("LEGAL_LEARN_DB must be set");
        let checkpoint =
            std::env::var("LEGAL_LEARN_CHECKPOINT").expect("LEGAL_LEARN_CHECKPOINT must be set");

        let started = std::time::Instant::now();
        let service = ChatService::open(ChatConfig {
            db_path: db,
            checkpoint_dir: checkpoint,
            small: false,
            model_name: "legal-learn-v1".to_string(),
            retrieval_config: None,
            top_k: 5,
        })
        .expect("opening chat service");
        eprintln!("open/model load: {:?}", started.elapsed());
        eprintln!("index: {}", service.model_label());

        let started = std::time::Instant::now();
        let answer = service.ask("전세금 반환 청구").expect("asking");
        eprintln!("ask: {:?}", started.elapsed());

        assert_eq!(answer.query, "전세금 반환 청구");
        assert_eq!(answer.passages.len(), 5);
        for (i, p) in answer.passages.iter().enumerate() {
            assert!(
                (-1.0..=1.0).contains(&p.similarity),
                "similarity out of range: {}",
                p.similarity
            );
            eprintln!(
                "{}. [{:.1}%] {} ({})",
                i + 1,
                100.0 * p.similarity,
                truncate_chars(&p.title, 60),
                p.collection
            );
            eprintln!("   {}", truncate_chars(&p.snippet, 120));
        }
        // Ordering comes from the fusion (BM25-first while the space is
        // collapsed), so cosines are not monotonic — and must not be
        // asserted as such. Determinism below pins stability instead.
        // Topicality: FTS-first means every reply matched a query term, so
        // most of the top-5 must show one in the title or the snippet.
        let topical = answer
            .passages
            .iter()
            .filter(|p| {
                ["전세", "보증금", "반환"]
                    .iter()
                    .any(|t| p.title.contains(t) || p.snippet.contains(t))
            })
            .count();
        eprintln!("topical: {topical}/5");
        assert!(topical >= 3, "replies drifted off the question's terms");

        // An off-topic question finds almost nothing: the reply stays
        // honestly small instead of filling up with strangers.
        let off_topic = service.ask("우주 탐사").expect("asking off-topic");
        eprintln!("off-topic passages: {}", off_topic.passages.len());
        for (i, p) in off_topic.passages.iter().enumerate() {
            eprintln!(
                "off {}. [{:.1}%] {} ({})",
                i + 1,
                100.0 * p.similarity,
                truncate_chars(&p.title, 60),
                p.collection
            );
        }

        // Determinism: the same question twice asks the same order.
        let again = service.ask("전세금 반환 청구").expect("asking again");
        let first: Vec<&str> = answer.passages.iter().map(|p| p.path.as_str()).collect();
        let second: Vec<&str> = again.passages.iter().map(|p| p.path.as_str()).collect();
        assert_eq!(first, second, "same question must rank the same passages");

        // Whole-document fetch behind an opened card.
        let body = service
            .document_text(&answer.passages[0].hash)
            .expect("reading document");
        assert!(body.len() > 100, "document body suspiciously short");
        assert!(
            !body.starts_with("---"),
            "frontmatter must not reach the reader"
        );

        // PDF export of the same passage renders real PDF bytes.
        let (stem, pdf) = service
            .render_passage_pdf(&answer.passages[0].hash)
            .expect("rendering PDF");
        assert!(!stem.is_empty(), "filename stem must not be empty");
        assert!(
            pdf.starts_with(b"%PDF"),
            "export must produce PDF bytes, got {} bytes starting with {:?}",
            pdf.len(),
            &pdf[..pdf.len().min(8)]
        );
        eprintln!("pdf: {stem}.pdf ({} bytes)", pdf.len());

        // Regression: conversational verbs must not become search terms, and
        // a compound like 벤처창업 must surface venture law, not noise.
        let venture = service
            .ask("벤처창업 법령을 보여줘")
            .expect("asking venture");
        for (i, p) in venture.passages.iter().enumerate() {
            eprintln!(
                "venture {}. [{:.1}%] {} ({})",
                i + 1,
                100.0 * p.similarity,
                truncate_chars(&p.title, 60),
                p.collection
            );
        }
        let venture_topical = venture
            .passages
            .iter()
            .filter(|p| {
                ["벤처", "창업", "법령"]
                    .iter()
                    .any(|t| p.title.contains(t) || p.snippet.contains(t))
            })
            .count();
        eprintln!(
            "venture topical: {venture_topical}/{}",
            venture.passages.len()
        );
        assert!(
            venture_topical >= 2,
            "venture replies drifted off the question's terms"
        );
    }

    fn truncate_chars(s: &str, n: usize) -> String {
        if s.chars().count() <= n {
            s.to_string()
        } else {
            s.chars().take(n).collect::<String>() + "…"
        }
    }
}
