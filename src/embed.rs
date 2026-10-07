use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufWriter, Write};

use crate::inference;

/// One query arriving on stdin, as a JSONL record.
///
/// JSONL rather than one query per line so a query may contain any
/// characters, including the newlines a plain-text protocol could not tell
/// apart from a record boundary.
#[derive(Deserialize)]
struct QueryLine {
    text: String,
}

/// One embedding leaving on stdout, as a JSONL record.
///
/// `dim` is stated per record rather than assumed by the reader, so a small
/// checkpoint (128-wide encoder, 384-wide projection) and a full one can be
/// told apart from the stream alone.
#[derive(Serialize)]
struct EmbeddingLine {
    index: usize,
    dim: usize,
    embedding: Vec<f32>,
}

/// run reads JSONL queries from stdin and writes JSONL embeddings to stdout.
///
/// stdout is the protocol and nothing else may share it: no progress lines,
/// no tracing. Diagnostics go to stderr, which is why main points the tracing
/// subscriber there. A consumer can therefore pipe stdout straight into a
/// parser, the way the Pulse desktop app does when it asks this binary to
/// embed a chat message.
///
/// Input is read line by line and encoded in batches: a caller embedding one
/// query pays one batch, and a caller embedding a corpus pays for the GPU
/// being fed more than one text at a time.
pub fn run(checkpoint_dir: &str, small: bool, batch_size: usize) -> Result<()> {
    let loaded = inference::load_model(checkpoint_dir, small)?;
    let batch_size = batch_size.max(1);

    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    let mut index: usize = 0;
    let mut pending: Vec<String> = Vec::with_capacity(batch_size);
    let mut flush = |pending: &mut Vec<String>,
                     out: &mut BufWriter<std::io::StdoutLock>|
     -> Result<()> {
        if pending.is_empty() {
            return Ok(());
        }
        let flat = inference::encode_texts(&loaded.model, &loaded.tokenizer, pending, batch_size)?;
        let dim = flat.len() / pending.len();
        for row in inference::embedding_rows(flat, pending.len()) {
            let line = EmbeddingLine {
                index,
                dim,
                embedding: row,
            };
            index += 1;
            serde_json::to_writer(&mut *out, &line).context("writing embedding record")?;
            out.write_all(b"\n")?;
        }
        out.flush()?;
        pending.clear();
        Ok(())
    };

    for line in stdin.lock().lines() {
        let line = line.context("reading stdin")?;
        if line.trim().is_empty() {
            continue;
        }
        let query: QueryLine =
            serde_json::from_str(&line).with_context(|| format!("parsing query record: {line}"))?;
        pending.push(query.text);
        if pending.len() >= batch_size {
            flush(&mut pending, &mut out)?;
        }
    }
    flush(&mut pending, &mut out)?;
    out.flush()?;

    tracing::info!(queries = index, "embedding complete");
    Ok(())
}
