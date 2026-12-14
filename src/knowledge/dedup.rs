//! De-duplication of `retrieve` results. Passages of one source that largely overlap become one
//! hit; passages of different sources with the same content keep only the best-ranked one.
use sha2::{Digest, Sha256};
use super::types::{Evidence, Location};

/// Same-source passages merge when their shared bytes cover at least this share of the shorter
/// one. Consecutive chunks of a section share a 64-token overlap of windows up to 448 tokens,
/// at least 1/7 (0.14) of the shorter chunk; chunks of different sections and chunks that are
/// not adjacent share nothing. So consecutive chunks that both rank become one hit, as the next
/// chunk used to be part of every excerpt, and a passage contained in another always merges.
pub const MERGE_OVERLAP: f64 = 0.1;
/// A merged hit stays within the bound that applied to an excerpt with its next chunk appended.
pub const MAX_MERGED_BYTES: usize = 8192;
/// Passages of different sources with a cosine similarity above this are near duplicates.
pub const DUPLICATE_COSINE: f64 = 0.97;
/// A normalized passage counts as contained in another only from this many characters on, so
/// that a short phrase is not mistaken for a copy.
pub const MIN_CONTAINED_CHARS: usize = 64;

/// Bytes shared by two locations of one source version, as a share of the shorter one.
pub fn overlap_share(a: &Location, b: &Location) -> f64 {
    let shared = a.end.min(b.end).saturating_sub(a.start.max(b.start));
    let shorter = (a.end - a.start).min(b.end - b.start);
    if shorter == 0 { 0.0 } else { shared as f64 / shorter as f64 }
}

/// What distinguishes the content of a passage: Markdown heading lines are dropped (a document
/// chunk starts with its section heading, a copied passage usually does not), then only
/// lowercase letters and digits remain, so whitespace, punctuation and markup do not count.
pub fn normalize(text: &str) -> String {
    text.lines().filter(|line| {
        let trimmed = line.trim_start();
        let level = trimmed.chars().take_while(|character| *character == '#').count();
        !((1..=6).contains(&level) && trimmed[level..].starts_with(' '))
    }).flat_map(str::chars).filter(|character| character.is_alphanumeric()).flat_map(char::to_lowercase).collect()
}

/// The content identity of one passage.
pub struct Fingerprint {
    normalized: String,
    characters: usize,
    hash: [u8; 32],
    vector: Option<Vec<f32>>,
}

impl Fingerprint {
    pub fn new(text: &str, vector: Option<Vec<f32>>) -> Self {
        let normalized = normalize(text);
        let hash = Sha256::digest(normalized.as_bytes()).into();
        Self { characters: normalized.chars().count(), normalized, hash, vector }
    }

    /// Same normalized text (by hash), one normalized text containing the other, or embeddings
    /// with a cosine similarity above DUPLICATE_COSINE.
    pub fn duplicates(&self, other: &Self) -> bool {
        if self.characters > 0 && self.hash == other.hash { return true; }
        let (shorter, longer) = if self.characters <= other.characters { (self, other) } else { (other, self) };
        if shorter.characters >= MIN_CONTAINED_CHARS && longer.normalized.contains(shorter.normalized.as_str()) { return true; }
        match (&self.vector, &other.vector) { (Some(a), Some(b)) => cosine(a, b) > DUPLICATE_COSINE, _ => false }
    }

    /// Takes the content of a merged same-source passage into account.
    pub fn extend(&mut self, text: &str) {
        *self = Self::new(text, self.vector.take());
    }
}

pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut left, mut right) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        dot += f64::from(*x) * f64::from(*y);
        left += f64::from(*x) * f64::from(*x);
        right += f64::from(*y) * f64::from(*y);
    }
    if left == 0.0 || right == 0.0 { 0.0 } else { dot / (left.sqrt() * right.sqrt()) }
}

/// Extends `hit` to the union of its range and an overlapping passage of the same source
/// version. `text` is the source body over `location`. Returns false if the ranges are
/// disjoint, the union exceeds MAX_MERGED_BYTES, or the offsets do not fit the texts.
pub fn merge(hit: &mut Evidence, text: &str, location: &Location) -> bool {
    let current = &hit.location;
    if location.start >= current.end || location.end <= current.start || text.len() != location.end - location.start
        || current.end.max(location.end) - current.start.min(location.start) > MAX_MERGED_BYTES { return false; }
    let prefix = if location.start < current.start { text.get(..current.start - location.start) } else { Some("") };
    let suffix = if location.end > current.end { text.get(current.end - location.start..) } else { Some("") };
    let (Some(prefix), Some(suffix)) = (prefix, suffix) else { return false };
    hit.excerpt = format!("{prefix}{}{suffix}", hit.excerpt);
    hit.location.start = current.start.min(location.start);
    hit.location.end = hit.location.end.max(location.end);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn location(start: usize, end: usize) -> Location { Location { start, end, ..Default::default() } }

    #[test]
    fn overlap_share_is_relative_to_the_shorter_passage() {
        assert_eq!(overlap_share(&location(0, 100), &location(80, 120)), 0.5);
        // Two full chunks of 448 tokens with the 64-token overlap.
        assert!(overlap_share(&location(0, 448), &location(384, 832)) >= MERGE_OVERLAP);
        assert_eq!(overlap_share(&location(0, 100), &location(10, 20)), 1.0);
        assert_eq!(overlap_share(&location(0, 100), &location(100, 200)), 0.0);
    }

    #[test]
    fn normalization_ignores_headings_spacing_punctuation_and_case() {
        assert_eq!(normalize("## 缓存穿透\n\nRedis 的 Key，不存在！\n"), normalize("redis的key不存在"));
        assert_eq!(normalize("#hashtag stays"), "hashtagstays");
        assert_ne!(normalize("a b"), normalize("a c"));
    }

    #[test]
    fn copies_are_duplicates_and_short_phrases_are_not() {
        let paragraph = "缓存穿透是指请求的键在缓存和数据库里都不存在，每次请求都会落到数据库上。恶意请求或者程序错误生成的随机 ID 会让数据库压力迅速升高，常见做法是缓存空值或者使用布隆过滤器。";
        let chunk = format!("## 缓存穿透\n\n{paragraph}\n\n## 缓存雪崩\n\n缓存雪崩是指大量键在同一时刻过期。");
        assert!(Fingerprint::new(paragraph, None).duplicates(&Fingerprint::new(&format!("## 缓存穿透\n\n{paragraph}"), None)), "same text after normalization");
        assert!(normalize(paragraph).chars().count() >= MIN_CONTAINED_CHARS);
        assert!(Fingerprint::new(paragraph, None).duplicates(&Fingerprint::new(&chunk, None)), "copied paragraph inside a longer chunk");
        assert!(!Fingerprint::new("缓存穿透", None).duplicates(&Fingerprint::new(&chunk, None)), "a short phrase is not a copy");
        assert!(!Fingerprint::new("", None).duplicates(&Fingerprint::new("。", None)), "empty texts are not duplicates");
        let near = |angle: f32| Some(vec![angle.cos(), angle.sin()]);
        assert!(Fingerprint::new("一", near(0.0)).duplicates(&Fingerprint::new("二", near(0.2))), "cos 0.980");
        assert!(!Fingerprint::new("一", near(0.0)).duplicates(&Fingerprint::new("二", near(0.3))), "cos 0.955");
    }

    #[test]
    fn merge_takes_the_union_of_overlapping_ranges() {
        let body = "0123456789abcdefghij";
        let mut hit = Evidence { excerpt_truncated: false, citation: 1, chunk_id: 1, source_id: "s".into(), kind: "document".into(), revision: 1, title: String::new(),
            project: String::new(), tags: Vec::new(), excerpt: body[5..12].into(), location: location(5, 12), relevance: 1.0,
            relative_score: None, semantic_similarity: None, score: None, sources: Vec::new(), applicability: None, score_reason: None, updated_at_ms: None, section_path: None,
            context: None, duplicates: Vec::new(), rerank_score: None };
        assert!(merge(&mut hit, &body[10..16], &location(10, 16)));
        assert_eq!((hit.excerpt.as_str(), hit.location.start, hit.location.end), (&body[5..16], 5, 16));
        assert!(merge(&mut hit, &body[2..7], &location(2, 7)));
        assert_eq!((hit.excerpt.as_str(), hit.location.start, hit.location.end), (&body[2..16], 2, 16));
        assert!(!merge(&mut hit, &body[16..20], &location(16, 20)), "disjoint ranges are not merged");
        let long = "x".repeat(9000);
        let mut hit = Evidence { excerpt: long[..5000].into(), location: location(0, 5000), ..hit };
        assert!(!merge(&mut hit, &long[4000..9000], &location(4000, 9000)), "the union would exceed MAX_MERGED_BYTES");
        assert!(merge(&mut hit, &long[4000..8192], &location(4000, 8192)));
    }
}
