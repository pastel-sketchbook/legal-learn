//! Retrieval tuning: stopwords and particles, loaded from RON.
//!
//! These lists are language data, not code: editing them must not require a
//! recompile. `assets/retrieval.ron` is the source of truth in the repo; the
//! same file ships in the app bundle (`Resources/retrieval.ron`) and can be
//! pointed anywhere with `--retrieval-config`. Whatever the source, it is
//! parsed once at open — a broken file fails startup loudly rather than
//! silently emptying every reply.

use anyhow::{Context, Result};

/// What the full-text side of retrieval matches on.
///
/// - `stopwords`: eojeols dropped before matching. Function words (대한)
///   and conversational verbs (보여줘) that never appear in legal text and
///   would zero out an AND query.
/// - `trailing_particles`: single syllables stripped from the end of longer
///   eojeols before matching (분쟁에 → 분쟁, which then also matches 분쟁의).
/// - `generic_terms`: document-type words (법령, 법률) that describe the kind
///   of answer rather than its topic. They stay in the AND query but never
///   drive the OR fallback while a specific term exists.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct RetrievalConfig {
    pub stopwords: Vec<String>,
    #[serde(default)]
    pub generic_terms: Vec<String>,
    pub trailing_particles: Vec<char>,
}

impl RetrievalConfig {
    /// Parse a config file. Missing keys fail: an explicit file that parses
    /// halfway would silently change matching behavior.
    pub fn load(path: &str) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading retrieval config: {path}"))?;
        ron::from_str(&text).with_context(|| format!("parsing retrieval config: {path}"))
    }

    /// The config compiled into the binary: what runs when no file is given.
    pub fn embedded() -> Result<Self> {
        ron::from_str(include_str!("../assets/retrieval.ron")).context("parsing embedded config")
    }
}

/// Words of the question that can face the full-text index.
///
/// Korean compounds carry their meaning whole ("전세보증금"), so terms are
/// eojeols, not morphemes: split on whitespace and punctuation, strip one
/// layer of trailing particles, and drop function words and stubs. What
/// remains must appear — as a token prefix — in a candidate document.
pub fn content_terms(query: &str, config: &RetrievalConfig) -> Vec<String> {
    let mut terms = Vec::new();
    for raw in query.split(|c: char| c.is_whitespace() || ".,?!\"'()[]{};:-".contains(c)) {
        let mut token = raw.replace('*', "");
        if token.is_empty() {
            continue;
        }
        // Strip attached particles: 분쟁에 → 분쟁. Bounded so a bare
        // particle ("에") never strips down to nothing, and a two-syllable
        // word never loses one (사과 stays 사과).
        loop {
            if token.chars().count() <= 2 {
                break;
            }
            let stripped: String = token
                .trim_end_matches(&config.trailing_particles[..])
                .to_string();
            if stripped.len() == token.len() {
                break;
            }
            token = stripped;
        }
        if token.chars().count() < 2 || config.stopwords.iter().any(|s| s == &token) {
            continue;
        }
        if !terms.iter().any(|t| t == &token) {
            terms.push(token);
        }
    }
    terms
}

/// Byte ranges of every query-term occurrence in a displayed text.
///
/// Terms highlight as substrings ("분쟁" lights up inside "분쟁에"), which
/// mirrors the prefix matching that selected the document. Ranges are sorted
/// and merged, on char boundaries, ready for `StyledText::with_highlights`.
/// Presentation lives in the GUI; the ranges are pure logic, so they live
/// here, tested.
pub fn match_ranges(text: &str, terms: &[String]) -> Vec<(usize, usize)> {
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for term in terms {
        if term.is_empty() {
            continue;
        }
        let mut start = 0;
        while start < text.len() {
            let Some(pos) = text[start..].find(term) else {
                break;
            };
            let s = start + pos;
            let e = s + term.len();
            if text.is_char_boundary(s) && text.is_char_boundary(e) {
                ranges.push((s, e));
            }
            start = e.max(start + 1);
        }
    }
    ranges.sort();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (s, e) in ranges {
        if let Some(last) = merged.last_mut()
            && s <= last.1
        {
            last.1 = last.1.max(e);
            continue;
        }
        merged.push((s, e));
    }
    merged
}

/// Render terms as an FTS5 query: every term prefix-matched (
/// 전세보증금 and 전세사기 alike), ANDed by default, ORed for the fallback
/// pass. Quoting mirrors legal-ko's builder: tokens with FTS5 syntax
/// characters are quoted rather than rejected.
pub fn build_fts_query(terms: &[String], or: bool) -> String {
    let mut out = String::new();
    let mut first = true;
    for term in terms {
        let token = term.replace('*', "");
        if token.is_empty() {
            continue;
        }
        if !first {
            out.push_str(if or { " OR " } else { " " });
        }
        first = false;
        let needs_quote = token.contains(['-', '(', ')', '"', ':', '/']);
        if needs_quote {
            out.push('"');
            out.push_str(&token.replace('"', "\"\""));
            out.push('"');
        } else {
            out.push_str(&token);
        }
        out.push('*');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config() -> RetrievalConfig {
        RetrievalConfig::embedded().expect("embedded config parses")
    }

    #[test]
    fn embedded_config_loads() {
        let config = test_config();
        assert!(config.stopwords.contains(&"보여줘".to_string()));
        assert!(config.generic_terms.contains(&"법령".to_string()));
        assert!(config.trailing_particles.contains(&'에'));
    }

    #[test]
    fn terms_split_strip_and_stop() {
        // 법을 stays whole: stripping it to 법 would also eat real words
        // (사과 → 사), and 법을* matches the literal eojeol.
        assert_eq!(
            content_terms("전세보증금 반환 분쟁에 대한 법을 찾아줘", &test_config()),
            vec!["전세보증금", "반환", "분쟁", "법을"]
        );
    }

    #[test]
    fn terms_drop_conversational_verbs() {
        // The failing query from the GUI: 보여줘 must not become a term.
        assert_eq!(
            content_terms("벤처창업 법령을 보여줘", &test_config()),
            vec!["벤처창업", "법령"]
        );
    }

    #[test]
    fn terms_drop_dupes() {
        assert_eq!(
            content_terms("절도 절도죄의 처벌", &test_config()),
            vec!["절도", "절도죄", "처벌"]
        );
    }

    #[test]
    fn terms_keep_greeting_as_term() {
        // A greeting is a legitimate (if hopeless) term: it finds no
        // documents and the reply comes back honestly empty.
        assert_eq!(content_terms("안녕?", &test_config()), vec!["안녕"]);
    }

    #[test]
    fn terms_empty_when_only_function_words() {
        assert!(content_terms("대한 찾아줘", &test_config()).is_empty());
    }

    #[test]
    fn terms_keep_statute_refs() {
        assert_eq!(
            content_terms("민법 제750조", &test_config()),
            vec!["민법", "제750조"]
        );
    }

    #[test]
    fn fts_query_and_and_or() {
        let terms = vec!["전세금".to_string(), "반환".to_string()];
        assert_eq!(build_fts_query(&terms, false), "전세금* 반환*");
        assert_eq!(build_fts_query(&terms, true), "전세금* OR 반환*");
    }

    #[test]
    fn fts_query_quotes_special_chars() {
        let terms = vec!["제34조의2(1)".to_string()];
        assert_eq!(build_fts_query(&terms, false), "\"제34조의2(1)\"*");
    }

    #[test]
    fn match_ranges_finds_substrings() {
        let terms = vec!["분쟁".to_string(), "반환".to_string()];
        let text = "분쟁에 대한 반환과 분쟁";
        let ranges = match_ranges(text, &terms);
        assert_eq!(ranges.len(), 3);
        for (s, e) in &ranges {
            assert!(text.is_char_boundary(*s) && text.is_char_boundary(*e));
            assert!(["분쟁", "반환"].contains(&&text[*s..*e]));
        }
    }

    #[test]
    fn match_ranges_merges_overlaps() {
        let terms = vec!["전세".to_string(), "전세금".to_string()];
        assert_eq!(match_ranges("전세금", &terms), vec![(0, "전세금".len())]);
        assert!(match_ranges("아무 말", &terms).is_empty());
    }

    #[test]
    fn config_from_file_overrides() {
        let dir = std::env::temp_dir().join("chat-core-test-ron");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("retrieval.ron");
        std::fs::write(&path, "(stopwords: [\"전세\"], trailing_particles: [])").unwrap();
        let config = RetrievalConfig::load(path.to_str().unwrap()).unwrap();
        // Missing generic_terms defaults to empty rather than failing.
        assert!(config.generic_terms.is_empty());
        // 전세 is now a stopword: the term vanishes.
        assert_eq!(
            content_terms("전세금 반환", &config),
            vec!["전세금", "반환"]
        );
    }

    #[test]
    fn config_missing_key_fails() {
        let dir = std::env::temp_dir().join("chat-core-test-ron-bad");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("retrieval.ron");
        std::fs::write(&path, "(stopwords: [])").unwrap();
        assert!(RetrievalConfig::load(path.to_str().unwrap()).is_err());
    }
}
