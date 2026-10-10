use anyhow::{Context, Result};
use rusqlite::Connection;
use serde::Serialize;
use std::io::{BufWriter, Write};

/// A training pair extracted from precedent data.
/// anchor = 판결요지 (ruling summary), positive = 참조조문 section or 사건명.
#[derive(Debug, Clone)]
pub struct TextPair {
    pub anchor: String,
    pub positive: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct CorpusStats {
    pub documents: usize,
    pub precedent_documents: usize,
    pub law_documents: usize,
    pub training_pairs: usize,
}

/// Load (판결요지, 참조조문/사건명) pairs from precedents in data.db.
pub fn load_pairs(db_path: &str) -> Result<Vec<TextPair>> {
    load_pairs_limited(db_path, None)
}

/// Load training pairs from all collections with an optional cap for fast debugging.
pub fn load_pairs_limited(db_path: &str, limit: Option<usize>) -> Result<Vec<TextPair>> {
    let conn = Connection::open(db_path).with_context(|| format!("opening database: {db_path}"))?;

    let mut pairs = Vec::new();

    // 1. Precedent pairs: 판결요지 → 참조조문/사건명
    load_precedent_pairs(&conn, &mut pairs, limit)?;
    let precedent_count = pairs.len();

    // 2. Law pairs: article heading → article body
    let law_limit = limit.map(|l| l.saturating_sub(pairs.len()));
    if law_limit != Some(0) {
        load_law_pairs(&conn, &mut pairs, law_limit)?;
    }

    tracing::info!(
        precedent = precedent_count,
        law = pairs.len() - precedent_count,
        total = pairs.len(),
        "loaded training pairs"
    );
    Ok(pairs)
}

fn load_precedent_pairs(
    conn: &Connection,
    pairs: &mut Vec<TextPair>,
    limit: Option<usize>,
) -> Result<()> {
    let mut stmt = conn.prepare(
        "SELECT c.doc FROM content c
     JOIN documents d ON d.hash = c.hash
     WHERE d.collection = 'precedents' AND d.active = 1",
    )?;

    let rows = stmt.query_map([], |row| {
        let doc: String = row.get(0)?;
        Ok(doc)
    })?;

    for row in rows {
        let doc = row?;
        if let Some(pair) = extract_precedent_pair(&doc) {
            pairs.push(pair);
            if limit.is_some_and(|l| pairs.len() >= l) {
                break;
            }
        }
    }
    Ok(())
}

fn load_law_pairs(
    conn: &Connection,
    pairs: &mut Vec<TextPair>,
    limit: Option<usize>,
) -> Result<()> {
    let mut stmt = conn.prepare(
        "SELECT c.doc FROM content c
     JOIN documents d ON d.hash = c.hash
     WHERE d.collection = 'laws' AND d.active = 1",
    )?;

    let rows = stmt.query_map([], |row| {
        let doc: String = row.get(0)?;
        Ok(doc)
    })?;

    for row in rows {
        let doc = row?;
        let law_pairs = extract_law_pairs(&doc);
        for pair in law_pairs {
            pairs.push(pair);
            if limit.is_some_and(|l| pairs.len() >= l) {
                return Ok(());
            }
        }
    }
    Ok(())
}

pub fn inspect_corpus(db_path: &str) -> Result<CorpusStats> {
    let conn = Connection::open(db_path).with_context(|| format!("opening database: {db_path}"))?;

    let documents = count_active_documents(&conn, None)?;
    let precedent_documents = count_active_documents(&conn, Some("precedents"))?;
    let law_documents = count_active_documents(&conn, Some("laws"))?;
    let training_pairs = load_pairs(db_path)?.len();

    Ok(CorpusStats {
        documents,
        precedent_documents,
        law_documents,
        training_pairs,
    })
}

fn count_active_documents(conn: &Connection, collection: Option<&str>) -> Result<usize> {
    let sql = if collection.is_some() {
        "SELECT COUNT(*) FROM documents WHERE active = 1 AND collection = ?1"
    } else {
        "SELECT COUNT(*) FROM documents WHERE active = 1"
    };

    let count = match collection {
        Some(collection) => conn.query_row(sql, [collection], |row| row.get(0))?,
        None => conn.query_row(sql, [], |row| row.get(0))?,
    };

    Ok(count)
}

/// Extract structured fields from a precedent markdown document.
fn extract_precedent_pair(doc: &str) -> Option<TextPair> {
    let summary = extract_section(doc, "판결요지")?;
    // Prefer 참조조문 as the positive; fall back to 사건명 from frontmatter
    let positive =
        extract_section(doc, "참조조문").or_else(|| extract_frontmatter_field(doc, "사건명"))?;

    if summary.len() < 20 || positive.len() < 5 {
        return None;
    }

    Some(TextPair {
        anchor: summary,
        positive,
    })
}

/// Extract (article heading, article body) pairs from a law document.
/// Each `##### 제N조 (title)` becomes a pair: title → body.
fn extract_law_pairs(doc: &str) -> Vec<TextPair> {
    let mut pairs = Vec::new();
    let title = extract_frontmatter_field(doc, "제목").unwrap_or_default();

    // Find article headings: ##### 제N조 (...)
    let lines: Vec<&str> = doc.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i].trim();
        if line.starts_with("##### 제") && line.contains('조') {
            let heading = line.trim_start_matches('#').trim().to_string();
            // Collect body until next heading
            let mut body = String::new();
            i += 1;
            while i < lines.len() {
                let next = lines[i];
                if next.trim().starts_with('#') {
                    break;
                }
                if !next.trim().is_empty() {
                    if !body.is_empty() {
                        body.push(' ');
                    }
                    body.push_str(next.trim());
                }
                i += 1;
            }

            if heading.len() >= 5 && body.len() >= 20 {
                // Pair 1: article heading → article body
                pairs.push(TextPair {
                    anchor: heading.clone(),
                    positive: body.clone(),
                });
                // Pair 2: law title → article heading (cross-reference)
                if !title.is_empty() {
                    pairs.push(TextPair {
                        anchor: title.clone(),
                        positive: heading,
                    });
                }
            }
        } else {
            i += 1;
        }
    }
    pairs
}

/// A corpus passage with its stored embedding, as one JSONL record.
///
/// This is the handoff format for search consumers that cannot read the
/// qmd database themselves: a self-contained file carrying both the text a
/// result should show and the vector to search by, so the consumer needs
/// neither this database nor a copy of its schema.
#[derive(Serialize)]
pub struct PassageRecord {
    pub hash: String,
    pub collection: String,
    pub path: String,
    pub title: String,
    pub snippet: String,
    pub embedding: Vec<f32>,
}

/// export_jsonl writes every active document that has an embedding under
/// `model` to `out_path`, one PassageRecord per line, and returns the count.
///
/// It reads vectors the `export` command already stored rather than running
/// the model: re-embedding here would duplicate the checkpoint-loading path
/// and could drift from what the vec0 index holds. Only seq 0 / pos 0 rows
/// are taken, which is what `export` writes — one whole-document vector per
/// document.
///
/// `limit` caps the record count, for trying a downstream index on a slice
/// of the corpus before committing to the whole thing.
pub fn export_jsonl(
    db_path: &str,
    out_path: &str,
    model: &str,
    limit: Option<usize>,
) -> Result<usize> {
    let conn = Connection::open(db_path).with_context(|| format!("opening database: {db_path}"))?;

    let mut stmt = conn.prepare(
        "SELECT d.hash, d.collection, d.path, d.title, c.doc, cv.embedding
         FROM content_vectors cv
         JOIN documents d ON d.hash = cv.hash
         JOIN content c ON c.hash = cv.hash
         WHERE cv.model = ?1 AND cv.seq = 0 AND cv.pos = 0 AND d.active = 1
         ORDER BY d.collection, d.path",
    )?;

    let file = std::fs::File::create(out_path)
        .with_context(|| format!("creating output file: {out_path}"))?;
    let mut out = BufWriter::new(file);

    let mut rows = stmt.query([model])?;
    let mut written = 0usize;
    while let Some(row) = rows.next()? {
        let collection: String = row.get(1)?;
        let embedding_json: String = row.get(5)?;
        let embedding: Vec<f32> = serde_json::from_str(&embedding_json)
            .with_context(|| format!("parsing stored embedding for a document in {collection}"))?;
        let record = PassageRecord {
            hash: row.get(0)?,
            collection: collection.clone(),
            path: row.get(2)?,
            title: row.get(3)?,
            snippet: snippet_of(&collection, row.get::<_, String>(4)?.as_str()),
            embedding,
        };
        serde_json::to_writer(&mut out, &record)?;
        out.write_all(b"\n")?;
        written += 1;
        if limit.is_some_and(|l| written >= l) {
            break;
        }
        if written.is_multiple_of(50_000) {
            // Progress goes to stderr: stdout is never part of this
            // command's contract, but keeping it clean costs nothing here
            // and keeps the file-writing path honest if it ever is.
            tracing::info!(written, "exporting passages");
        }
    }
    out.flush().context("flushing output file")?;

    tracing::info!(records = written, out = %out_path, "passage export complete");
    Ok(written)
}

/// snippet_of picks the text worth showing when a document comes back as a
/// search result.
///
/// The whole document is what was embedded, but a whole legal document is
/// not what fits in a result card. For precedents the 판결요지 (holding) is
/// the part a reader wants first, and it exists in nearly every precedent
/// document; the 판시사항 (issue) is the fallback. Laws and other collections
/// have no single summary section, so their snippet is the body under the
/// frontmatter. Everything is capped so one record stays a reasonable size
/// in a JSONL the consumer will read whole.
const SNIPPET_MAX_CHARS: usize = 1_500;

pub fn snippet_of(collection: &str, doc: &str) -> String {
    let chosen: String = if collection == "precedents" {
        extract_section(doc, "판결요지")
            .or_else(|| extract_section(doc, "판시사항"))
            .unwrap_or_else(|| body_after_frontmatter(doc))
    } else {
        body_after_frontmatter(doc)
    };
    chosen.chars().take(SNIPPET_MAX_CHARS).collect()
}

/// body_after_frontmatter drops the YAML frontmatter block, which is
/// indexing metadata (일련번호, 출처) rather than anything a reader asked
/// the search for, and the first heading, which repeats the title the
/// record already carries. Public because the chat GUI shows whole documents
/// through it.
pub fn body_after_frontmatter(doc: &str) -> String {
    let body = if let Some(rest) = doc.strip_prefix("---") {
        match rest.find("\n---") {
            Some(end) => rest[end + 4..].trim(),
            None => doc.trim(),
        }
    } else {
        doc.trim()
    };
    match body.lines().next() {
        Some(first) if first.starts_with("# ") => body[first.len()..].trim().to_string(),
        _ => body.to_string(),
    }
}

/// Extract text under a `## heading` section.
fn extract_section(doc: &str, heading: &str) -> Option<String> {
    let marker = format!("## {heading}");
    let start = doc.find(&marker)?;
    let after = start + marker.len();
    let rest = &doc[after..];

    // Take text until the next heading or end
    let end = rest.find("\n## ").unwrap_or(rest.len());
    let text = rest[..end].trim();

    if text.is_empty() {
        None
    } else {
        Some(text.to_string())
    }
}

/// Extract a YAML frontmatter field value.
fn extract_frontmatter_field(doc: &str, field: &str) -> Option<String> {
    if !doc.starts_with("---") {
        return None;
    }
    let end = doc[3..].find("---")?;
    let frontmatter = &doc[3..3 + end];

    for line in frontmatter.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix(field) {
            let rest = rest.trim_start_matches(':').trim();
            if !rest.is_empty() {
                return Some(rest.to_string());
            }
        }
    }
    None
}
