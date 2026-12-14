//! Text analysis shared by the legacy experience search and the unified retrieval: one
//! tokenizer, one stopword list, one domain lexicon and one identifier rule set.
//!
//! Index text and queries go through the same functions. Han text is segmented by jieba
//! with HMM; terms of the domain lexicon (pure Han project names, tags and short title
//! terms that jieba would split) stay whole. Other alphanumeric runs are lowercased words;
//! purely alphabetic ASCII words get a light English stem (plural, past tense, -ing).
//! The FTS5 tables store this analysed text, so any change here bumps `TOKENIZER_POLICY`
//! and the stored text is rebuilt.
use std::{borrow::Cow, collections::{HashMap, HashSet}, sync::{LazyLock, atomic::{AtomicBool, Ordering}}};
use rusqlite::{Connection, OptionalExtension, params};
use crate::error::Result;

/// Version of the analysis and of the indexed fields. Full-text rows record the policy
/// they were written with. 3 adds the applicability and tags of experiences and the
/// heading path of document sections to the unified index's title field.
pub const TOKENIZER_POLICY: i64 = 3;

static JIEBA: LazyLock<jieba_rs::Jieba> = LazyLock::new(jieba_rs::Jieba::new);
static STEMMING: AtomicBool = AtomicBool::new(true);

/// Evaluation switch: compares retrieval with and without stemming. It must be set before
/// any text is indexed; changing it on a populated index makes index and queries disagree.
#[doc(hidden)]
pub fn set_stemming(enabled: bool) { STEMMING.store(enabled, Ordering::SeqCst); }

/// Function words: never content, whatever the question form.
const STOPWORDS: &[&str] = &[
    "的", "了", "着", "过", "是", "在", "和", "与", "及", "或", "或者", "也", "都", "就", "还", "而", "并", "但", "被", "把",
    "将", "对", "从", "向", "给", "让", "这", "那", "这个", "那个", "这些", "那些", "这样", "那样", "一个", "一种", "一些",
    "吗", "呢", "吧", "啊", "呀", "嘛", "么", "啦", "哦", "得", "地", "之", "其", "以", "于", "为", "所", "该",
    "a", "an", "the", "and", "or", "but", "if", "of", "in", "on", "at", "to", "for", "from", "by", "with", "about", "into",
    "as", "is", "are", "was", "were", "be", "been", "being", "am", "it", "its", "this", "that", "these", "those", "there",
    "i", "me", "my", "we", "our", "you", "your", "he", "she", "they", "them", "their", "any", "some", "so", "than", "then",
];

/// Interrogatives, auxiliaries and request verbs: the form of a question, not its subject.
const QUESTION_WORDS: &[&str] = &[
    "怎么", "怎样", "怎么样", "怎么办", "如何", "什么", "什么样", "为什么", "为何", "是否", "能否", "可否", "有没有",
    "哪些", "哪个", "哪里", "哪儿", "哪", "多少", "几", "应该", "应当", "可以", "能够", "能", "会", "要", "需要", "想",
    "请问", "请", "一下", "时候", "情况",
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how", "do", "does", "did", "can", "could", "should",
    "would", "will", "shall", "may", "might", "must", "please", "tell", "explain", "mean", "means", "meaning",
];

static STOP: LazyLock<HashSet<&'static str>> = LazyLock::new(|| STOPWORDS.iter().chain(QUESTION_WORDS).copied().collect());

/// Whether a lowercase token carries no subject of its own in a query.
pub fn is_stopword(token: &str) -> bool { STOP.contains(token) }

pub fn is_han(character: char) -> bool {
    matches!(character, '\u{3400}'..='\u{4DBF}' | '\u{4E00}'..='\u{9FFF}' | '\u{F900}'..='\u{FAFF}' | '\u{20000}'..='\u{2FA1F}')
}

/// Domain terms kept whole by the tokenizer. Terms only ever accumulate: a removed source
/// leaves its terms behind, which keeps already analysed text valid.
#[derive(Debug, Default)]
pub struct Lexicon { generation: i64, terms: HashSet<String>, longest: usize }

impl Lexicon {
    pub fn generation(&self) -> i64 { self.generation }
    pub fn len(&self) -> usize { self.terms.len() }
    pub fn is_empty(&self) -> bool { self.terms.is_empty() }

    pub fn from_terms(generation: i64, terms: impl IntoIterator<Item = String>) -> Self {
        let terms: HashSet<String> = terms.into_iter().collect();
        let longest = terms.iter().map(|term| term.chars().count()).max().unwrap_or(0);
        Self { generation, terms, longest }
    }

    /// Loads the lexicon of a database; empty when the table does not exist yet.
    pub fn load(connection: &Connection) -> Result<Self> {
        if !table_exists(connection)? { return Ok(Self::default()); }
        let mut statement = connection.prepare("SELECT term FROM lexicon")?;
        let terms = statement.query_map([], |row| row.get::<_, String>(0))?.collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(Self::from_terms(generation(connection)?, terms))
    }

    /// Splits a Han run into (text, is_term) segments by forward maximum matching.
    fn segments<'a>(&self, run: &'a str) -> Vec<(&'a str, bool)> {
        if self.terms.is_empty() { return vec![(run, false)]; }
        let starts: Vec<usize> = run.char_indices().map(|(index, _)| index).chain(std::iter::once(run.len())).collect();
        let characters = starts.len() - 1;
        let mut segments = Vec::new();
        let (mut position, mut plain) = (0, 0);
        while position < characters {
            let longest = self.longest.min(characters - position);
            let term = (2..=longest).rev().map(|length| &run[starts[position]..starts[position + length]]).find(|candidate| self.terms.contains(*candidate));
            match term {
                Some(term) => {
                    if plain < position { segments.push((&run[starts[plain]..starts[position]], false)); }
                    segments.push((term, true));
                    position += term.chars().count();
                    plain = position;
                }
                None => position += 1,
            }
        }
        if plain < characters { segments.push((&run[starts[plain]..], false)); }
        segments
    }
}

fn table_exists(connection: &Connection) -> Result<bool> {
    Ok(connection.query_row("SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='lexicon')", [], |row| row.get(0))?)
}

pub const LEXICON_SCHEMA: &str = "CREATE TABLE IF NOT EXISTS lexicon(term TEXT PRIMARY KEY,generation INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS lexicon_generation ON lexicon(generation);";

/// The current lexicon generation: 0 when no term was ever added.
pub fn generation(connection: &Connection) -> Result<i64> {
    if !table_exists(connection)? { return Ok(0); }
    Ok(connection.prepare_cached("SELECT coalesce(max(generation),0) FROM lexicon")?.query_row([], |row| row.get(0))?)
}

/// Terms added after `generation`, for incremental rebuilds of analysed text.
pub fn terms_since(connection: &Connection, generation: i64) -> Result<Vec<String>> {
    let mut statement = connection.prepare("SELECT term FROM lexicon WHERE generation>?1 ORDER BY term")?;
    Ok(statement.query_map([generation], |row| row.get(0))?.collect::<std::result::Result<_, _>>()?)
}

/// Adds terms in one new generation and returns the terms that were new.
pub fn add_terms(connection: &Connection, candidates: &[String]) -> Result<Vec<String>> {
    if candidates.is_empty() { return Ok(Vec::new()); }
    connection.execute_batch(LEXICON_SCHEMA)?;
    let next = generation(connection)? + 1;
    let mut added = Vec::new();
    let mut statement = connection.prepare_cached("INSERT OR IGNORE INTO lexicon(term,generation) VALUES(?1,?2)")?;
    for term in candidates {
        if statement.execute(params![term, next])? > 0 { added.push(term.clone()); }
    }
    Ok(added)
}

/// Domain terms named by a source: pure Han runs of its project and tags (2..=12
/// characters) that jieba would split, and short title terms (2..=6 characters) that jieba
/// can only split into single characters somewhere, the sign of an unknown name.
/// ASCII names need no entry: alphanumeric runs are always kept whole.
pub fn candidate_terms(title: &str, project: &str, tags: &[String]) -> Vec<String> {
    let mut terms = Vec::new();
    let mut add = |text: &str, longest: usize, title: bool| {
        for run in han_runs(&crate::embedding::normalize_punctuation(text)) {
            let count = run.chars().count();
            if !(2..=longest).contains(&count) { continue; }
            let pieces = JIEBA.cut(run, true);
            let qualifies = if title { pieces.len() > 1 && pieces.iter().any(|piece| piece.chars().count() == 1) } else { pieces.len() > 1 };
            if qualifies && !terms.iter().any(|term: &String| term == run) { terms.push(run.to_owned()); }
        }
    };
    add(project, 12, false);
    for tag in tags { add(tag, 12, false); }
    add(title, 6, true);
    terms
}

fn han_runs(text: &str) -> Vec<&str> {
    let mut runs = Vec::new();
    let mut start = None;
    for (index, character) in text.char_indices().chain(std::iter::once((text.len(), ' '))) {
        match (is_han(character), start) {
            (true, None) => start = Some(index),
            (false, Some(begin)) => { runs.push(&text[begin..index]); start = None; }
            _ => {}
        }
    }
    runs
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode { Index, Query }

/// Calls `emit` for every token of `text`. In index mode a lexicon term also emits jieba's
/// own pieces, so the lexicon only adds tokens and partial queries still match.
fn analyse(lexicon: &Lexicon, text: &str, mode: Mode, emit: &mut dyn FnMut(Cow<'_, str>, bool)) {
    let text = crate::embedding::normalize_punctuation(text);
    let mut start = 0;
    let mut kind = 0_u8; // 0 separator, 1 Han, 2 other alphanumeric
    let classify = |character: char| if is_han(character) { 1 } else if character.is_alphanumeric() { 2 } else { 0 };
    for (index, character) in text.char_indices().chain(std::iter::once((text.len(), ' '))) {
        let next = classify(character);
        if next == kind { continue; }
        let run = &text[start..index];
        match kind {
            1 => for (segment, term) in lexicon.segments(run) {
                if !term || mode == Mode::Index {
                    for piece in JIEBA.cut_for_search(segment, true) {
                        if piece.chars().any(char::is_alphanumeric) { emit(Cow::Borrowed(piece), false); }
                    }
                }
                if term { emit(Cow::Borrowed(segment), true); }
            },
            2 => emit(word(run), false),
            _ => {}
        }
        start = index;
        kind = next;
    }
}

/// Lowercases an alphanumeric run and stems purely alphabetic ASCII words.
fn word(run: &str) -> Cow<'_, str> {
    let lower = if run.chars().any(char::is_uppercase) { Cow::Owned(run.to_lowercase()) } else { Cow::Borrowed(run) };
    if STEMMING.load(Ordering::Relaxed) && lower.len() > 2 && lower.bytes().all(|byte| byte.is_ascii_lowercase()) {
        Cow::Owned(stem(&lower))
    } else { lower }
}

/// Text stored in an FTS5 column: analysed tokens separated by spaces.
pub fn index_text(lexicon: &Lexicon, text: &str) -> String {
    let mut output = String::with_capacity(text.len() + text.len() / 2);
    analyse(lexicon, text, Mode::Index, &mut |token, _| {
        if !output.is_empty() { output.push(' '); }
        output.push_str(&token);
    });
    output
}

/// Analysed query tokens, stopwords included; lexicon terms are single tokens.
pub fn query_tokens(lexicon: &Lexicon, text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    analyse(lexicon, text, Mode::Query, &mut |token, _| tokens.push(token.into_owned()));
    tokens
}

/// An identifier written in a query. `hard` identifiers must occur literally in a result's
/// source; the others are matched as phrases and only rank passages that contain them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Identifier { pub literal: String, pub hard: bool }

/// Identifiers in a query, lowercase, deduplicated. Hard: names with `_` or `::`, versions
/// and addresses with at least three numeric parts (3.10.2, 127.0.0.1), and error codes made
/// of up to eight letters followed by at least four digits (E0499) or by a hyphen and at
/// least three digits (GW-1002). Soft: other hyphenated or dotted words whose parts have at
/// least two characters (kube-proxy, nginx.conf), letter-digit mixtures (x509, UTF-8, ERR-42)
/// and decimals. Leading and trailing `.`, `:` and `-` are sentence punctuation, and the
/// Chinese colon and full stop never join words (`panic：byte` is two words).
pub fn identifiers(query: &str) -> Vec<Identifier> {
    let normalized = normalize_query(query);
    let mut found: Vec<Identifier> = Vec::new();
    for word in normalized.split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | ':' | '-' | '.'))) {
        let word = word.trim_matches(|c: char| matches!(c, '.' | ':' | '-'));
        let Some(hard) = classify(word) else { continue; };
        let literal = word.to_ascii_lowercase();
        match found.iter_mut().find(|identifier| identifier.literal == literal) {
            Some(existing) => existing.hard |= hard,
            None => found.push(Identifier { literal, hard }),
        }
    }
    found.sort_by(|a, b| a.literal.cmp(&b.literal));
    found
}

fn classify(word: &str) -> Option<bool> {
    if word.is_empty() { return None; }
    if word.contains('_') || word.contains("::") { return Some(true); }
    let parts: Vec<&str> = word.split(['.', '-', ':']).collect();
    if parts.iter().any(|part| part.is_empty()) { return None; }
    let digits = |part: &str| part.bytes().all(|byte| byte.is_ascii_digit());
    let letters = |part: &str| part.bytes().all(|byte| byte.is_ascii_alphabetic());
    let version = word.split('.').count() >= 3 && word.trim_start_matches(['v', 'V']).split('.').all(digits);
    let code = (parts.len() == 1 && {
        let split = word.find(|c: char| c.is_ascii_digit()).unwrap_or(word.len());
        (1..=8).contains(&split) && letters(&word[..split]) && word.len() - split >= 4 && digits(&word[split..])
    }) || (word.contains('-') && !word.contains('.') && parts.len() >= 2 && letters(parts[0]) && parts[0].len() <= 8 && parts[1..].iter().all(|part| digits(part))
        && parts.last().is_some_and(|part| part.len() >= 3));
    if version || code { return Some(true); }
    let mixed = word.bytes().any(|byte| byte.is_ascii_digit()) && word.bytes().any(|byte| byte.is_ascii_alphabetic());
    let joined = parts.len() >= 2 && parts.iter().all(|part| part.len() >= 2) && word.bytes().any(|byte| byte.is_ascii_alphabetic());
    let decimal = parts.len() == 2 && word.contains('.') && parts.iter().all(|part| digits(part));
    (mixed || joined || decimal).then_some(false)
}

/// Whether lowercase `text` contains the identifier `literal` as a whole word: no ASCII
/// letter, digit or `_` directly before or after it, so 3.10.2 does not match 13.10.25.
/// Han text may touch it: 错误码gw-1002 names gw-1002.
pub fn contains_identifier(text: &str, literal: &str) -> bool {
    if literal.is_empty() { return false; }
    let joined = |character: Option<char>| character.is_some_and(|character| character.is_ascii_alphanumeric() || character == '_');
    text.match_indices(literal).any(|(start, _)| !joined(text[..start].chars().next_back()) && !joined(text[start + literal.len()..].chars().next()))
}

/// Lowercase literals of the hard identifiers a result's source must contain.
pub fn identifier_anchors(query: &str) -> Vec<String> {
    identifiers(query).into_iter().filter(|identifier| identifier.hard).map(|identifier| identifier.literal).collect()
}

/// One query unit: a single token, an identifier phrase or a compound.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Unit {
    /// Analysed tokens; more than one only for identifier phrases and compounds.
    pub tokens: Vec<String>,
    /// Other token sequences that match the unit: a compound written as one word or as two.
    pub alternatives: Vec<Vec<String>>,
    /// Lowercase query text the unit came from, for locating it in the original text.
    pub literal: String,
    pub identifier: bool,
}

impl Unit {
    /// FTS5 phrase string; with alternatives, every form joined by OR in parentheses.
    pub fn phrase(&self) -> String {
        let quoted = |tokens: &Vec<String>| format!("\"{}\"", tokens.join(" "));
        if self.alternatives.is_empty() { return quoted(&self.tokens); }
        format!("({})", std::iter::once(&self.tokens).chain(&self.alternatives).map(quoted).collect::<Vec<_>>().join(" OR "))
    }

    /// Whether analysed `haystack` tokens contain the unit in one of its forms.
    pub fn found_in(&self, haystack: &[&str]) -> bool {
        std::iter::once(&self.tokens).chain(&self.alternatives).any(|tokens| contains_phrase(haystack, tokens))
    }
}

/// A query reduced to its content: identifiers first, then the remaining tokens without
/// stopwords or question words.
#[derive(Clone, Debug, Default)]
pub struct Analysis {
    pub units: Vec<Unit>,
    /// Every unit including stopwords, for literal (all words) matching.
    pub literal_units: Vec<Unit>,
}

pub fn analyze(lexicon: &Lexicon, query: &str) -> Analysis {
    let normalized = normalize_query(query);
    let identifiers = identifiers(&normalized);
    let mut analysis = Analysis::default();
    let push = |units: &mut Vec<Unit>, unit: Unit| if !unit.tokens.is_empty() && !units.iter().any(|known| known.tokens == unit.tokens) { units.push(unit); };
    // Identifier spans are analysed whole and removed from the rest of the query.
    let mut rest = String::with_capacity(normalized.len());
    for word in split_keep(&normalized) {
        let trimmed = word.trim_matches(|c: char| matches!(c, '.' | ':' | '-'));
        if !trimmed.is_empty() && identifiers.iter().any(|identifier| identifier.literal == trimmed.to_ascii_lowercase()) {
            let unit = Unit { tokens: query_tokens(lexicon, trimmed), literal: trimmed.to_ascii_lowercase(), identifier: true, ..Default::default() };
            push(&mut analysis.units, unit.clone());
            push(&mut analysis.literal_units, unit);
            rest.push(' ');
        } else { rest.push_str(word); }
    }
    analyse(lexicon, &rest, Mode::Query, &mut |token, _| {
        let raw = token.into_owned();
        let unit = Unit { tokens: vec![raw.clone()], literal: raw.clone(), ..Default::default() };
        push(&mut analysis.literal_units, unit.clone());
        if !stop_token(&raw) { push(&mut analysis.units, unit); }
    });
    analysis
}

/// Query text with ASCII punctuation forms for identifier detection. The Chinese colon and
/// full stop end a clause, so they become spaces instead of the `:` and `.` that join the
/// parts of an identifier.
fn normalize_query(text: &str) -> String {
    crate::embedding::normalize_punctuation(&text.replace(['\u{FF1A}', '\u{3002}'], " "))
}

/// Stopword check of an analysed token: stems of stopwords are stopwords too.
fn stop_token(token: &str) -> bool { is_stopword(token) || STOP_STEMS.contains(token) }

static STOP_STEMS: LazyLock<HashSet<String>> = LazyLock::new(|| {
    STOPWORDS.iter().chain(QUESTION_WORDS).filter(|word| word.len() > 2 && word.bytes().all(|byte| byte.is_ascii_lowercase())).map(|word| stem(word)).collect()
});

/// Query words tried for splitting into two indexed words, at most.
const MAX_SPLIT_WORDS: usize = 8;

/// Matches English compounds however the query and the passages write them. Two adjacent
/// content words of the query whose concatenation is an indexed word become one unit with
/// that word as an alternative (`roll back` also finds `rollback`); a content word that splits
/// into two content words occurring as a phrase in the index gets that phrase as an
/// alternative (`rollback` also finds `roll back`). `occurs` tells whether analysed tokens
/// occur consecutively in some indexed passage: the index decides, there is no word list.
/// Identifiers, stopwords and words joined by punctuation are left alone.
pub fn compounds(analysis: &mut Analysis, query: &str, occurs: &mut dyn FnMut(&[String]) -> Result<bool>) -> Result<()> {
    // Lowercase ASCII words of the query, each with whether only whitespace separates it from
    // the word before.
    let mut words: Vec<(String, bool)> = Vec::new();
    let mut follows = false;
    for part in split_keep(&normalize_query(query)) {
        if part.chars().all(char::is_whitespace) { continue; }
        let trimmed = part.trim_matches(|c: char| matches!(c, '.' | ':' | '-'));
        let lower = trimmed.to_ascii_lowercase();
        let plain = !trimmed.is_empty() && trimmed.bytes().all(|byte| byte.is_ascii_alphabetic())
            && !analysis.units.iter().any(|unit| unit.identifier && unit.literal == lower);
        if plain { words.push((lower, follows && part.starts_with(trimmed))); }
        follows = plain && part.ends_with(trimmed);
    }
    let content = |raw: &str| raw.len() >= 2 && !stop_token(&word(raw));
    let single = |unit: &Unit, token: &str| !unit.identifier && unit.alternatives.is_empty() && unit.tokens.len() == 1 && unit.tokens[0] == token;
    let mut joined = vec![false; words.len()];
    for index in 1..words.len() {
        let ((first, _), (second, follows)) = (&words[index - 1], &words[index]);
        if joined[index - 1] || !follows || !content(first) || !content(second) { continue; }
        let compound = word(&format!("{first}{second}")).into_owned();
        if !occurs(std::slice::from_ref(&compound))? { continue; }
        let parts = vec![word(first).into_owned(), word(second).into_owned()];
        let Some(position) = analysis.units.iter().position(|unit| parts.iter().any(|part| single(unit, part))) else { continue; };
        analysis.units.retain(|unit| !parts.iter().any(|part| single(unit, part)));
        let unit = Unit { tokens: parts, alternatives: vec![vec![compound]], literal: format!("{first} {second}"), identifier: false };
        analysis.units.insert(position.min(analysis.units.len()), unit);
        (joined[index - 1], joined[index]) = (true, true);
    }
    let mut tried = 0;
    for (index, (raw, _)) in words.iter().enumerate() {
        if joined[index] || raw.len() < 5 || !content(raw) || tried == MAX_SPLIT_WORDS { continue; }
        let stemmed = word(raw).into_owned();
        let Some(unit) = analysis.units.iter_mut().find(|unit| single(unit, &stemmed)) else { continue; };
        tried += 1;
        for split in 2..=raw.len() - 2 {
            let (head, tail) = raw.split_at(split);
            if !content(head) || !content(tail) { continue; }
            let parts = vec![word(head).into_owned(), word(tail).into_owned()];
            if occurs(&parts[..1])? && occurs(&parts[1..])? && occurs(&parts)? { unit.alternatives.push(parts); }
        }
    }
    Ok(())
}

/// Splits text into identifier-candidate words and the separators between them, keeping both.
fn split_keep(text: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0;
    let mut inside = false;
    for (index, character) in text.char_indices() {
        let member = character.is_ascii_alphanumeric() || matches!(character, '_' | ':' | '-' | '.');
        if member != inside {
            if index > start { parts.push(&text[start..index]); }
            start = index;
            inside = member;
        }
    }
    if start < text.len() { parts.push(&text[start..]); }
    parts
}

impl Analysis {
    /// Any content unit: the default full-text candidate query.
    pub fn any_expression(&self) -> String { join(&self.units, " OR ") }
    /// Any token of a content unit, identifier phrases split into their tokens. BM25 scores
    /// each phrase once, so a phrase would weigh its tokens together as one term; the legacy
    /// search's BM25 correction keeps one term per token.
    pub fn any_token_expression(&self) -> String {
        let mut tokens: Vec<&str> = Vec::new();
        for token in self.units.iter().flat_map(|unit| &unit.tokens) {
            if !tokens.contains(&token.as_str()) { tokens.push(token); }
        }
        tokens.iter().map(|token| format!("\"{token}\"")).collect::<Vec<_>>().join(" OR ")
    }
    /// Every content unit; with only stopwords left, every word. Keyword mode.
    pub fn all_expression(&self) -> String {
        if self.units.is_empty() { join(&self.literal_units, " AND ") } else { join(&self.units, " AND ") }
    }
    /// Every word of the query including stopwords: literal matching.
    pub fn literal_expression(&self) -> String { join(&self.literal_units, " AND ") }
}

fn join(units: &[Unit], separator: &str) -> String { units.iter().map(Unit::phrase).collect::<Vec<_>>().join(separator) }

/// Porter stemmer steps 1a-1c and 5 (plurals, -ed, -ing, final y and e, double l) for
/// lowercase ASCII words: the inflections, not derivational suffixes.
pub fn stem(word: &str) -> String {
    let mut w: Vec<u8> = word.as_bytes().to_vec();
    if w.len() <= 2 { return word.to_owned(); }
    // Step 1a.
    if w.ends_with(b"sses") || w.ends_with(b"ies") { w.truncate(w.len() - 2); }
    else if !w.ends_with(b"ss") && w.ends_with(b"s") { w.pop(); }
    // Step 1b.
    let mut cleanup = false;
    if w.ends_with(b"eed") {
        if measure(&w[..w.len() - 3]) > 0 { w.pop(); }
    } else if w.ends_with(b"ed") && has_vowel(&w[..w.len() - 2]) { w.truncate(w.len() - 2); cleanup = true; }
    else if w.ends_with(b"ing") && has_vowel(&w[..w.len() - 3]) { w.truncate(w.len() - 3); cleanup = true; }
    if cleanup {
        if w.ends_with(b"at") || w.ends_with(b"bl") || w.ends_with(b"iz") { w.push(b'e'); }
        else if double_consonant(&w) && !matches!(w.last(), Some(b'l' | b's' | b'z')) { w.pop(); }
        else if measure(&w) == 1 && cvc(&w) { w.push(b'e'); }
    }
    // Step 1c.
    if w.ends_with(b"y") && has_vowel(&w[..w.len() - 1]) { let last = w.len() - 1; w[last] = b'i'; }
    // Step 5a and 5b.
    if w.ends_with(b"e") {
        let m = measure(&w[..w.len() - 1]);
        if m > 1 || (m == 1 && !cvc(&w[..w.len() - 1])) { w.pop(); }
    }
    if measure(&w) > 1 && w.ends_with(b"ll") { w.pop(); }
    String::from_utf8(w).unwrap_or_else(|_| word.to_owned())
}

fn consonant(w: &[u8], i: usize) -> bool {
    match w[i] {
        b'a' | b'e' | b'i' | b'o' | b'u' => false,
        b'y' => i == 0 || !consonant(w, i - 1),
        _ => true,
    }
}

/// Porter's m: the number of vowel-consonant sequences.
fn measure(w: &[u8]) -> usize {
    let mut m = 0;
    let mut previous_vowel = false;
    for i in 0..w.len() {
        let vowel = !consonant(w, i);
        if !vowel && previous_vowel { m += 1; }
        previous_vowel = vowel;
    }
    m
}

fn has_vowel(w: &[u8]) -> bool { (0..w.len()).any(|i| !consonant(w, i)) }

fn double_consonant(w: &[u8]) -> bool { w.len() >= 2 && w[w.len() - 1] == w[w.len() - 2] && consonant(w, w.len() - 1) }

fn cvc(w: &[u8]) -> bool {
    let n = w.len();
    n >= 3 && consonant(w, n - 3) && !consonant(w, n - 2) && consonant(w, n - 1) && !matches!(w[n - 1], b'w' | b'x' | b'y')
}

/// Whether `haystack` (analysed tokens) contains `phrase` as consecutive tokens.
pub fn contains_phrase(haystack: &[&str], phrase: &[String]) -> bool {
    match phrase.len() {
        0 => false,
        1 => haystack.contains(&phrase[0].as_str()),
        n => haystack.windows(n).any(|window| window.iter().zip(phrase).all(|(a, b)| *a == b.as_str())),
    }
}

/// Query symbols beyond this many are not used for exact-phrase matching, which bounds the
/// work per passage for pasted logs and long questions.
pub const MAX_PHRASE_SYMBOLS: usize = 128;

/// Calls `emit` for every symbol of exact-phrase matching: each Han character and each other
/// alphanumeric run, lowercased and stemmed like the full-text index. Whitespace and
/// punctuation are dropped, so a phrase matches across quotes, brackets and spacing.
fn phrase_symbols(text: &str, emit: &mut dyn FnMut(&str)) {
    let text = crate::embedding::normalize_punctuation(text);
    let mut start = None;
    for (index, character) in text.char_indices().chain(std::iter::once((text.len(), ' '))) {
        let han = is_han(character);
        let latin = !han && character.is_alphanumeric();
        if let Some(begin) = start && !latin {
            emit(&word(&text[begin..index]));
            start = None;
        }
        if han { emit(&text[index..index + character.len_utf8()]); } else if latin && start.is_none() { start = Some(index); }
    }
}

/// A query prepared for exact-phrase matching: where each of its symbols occurs.
#[derive(Clone, Debug, Default)]
pub struct Phrase { positions: HashMap<String, Vec<usize>>, len: usize }

impl Phrase {
    pub fn new(query: &str) -> Self {
        let mut phrase = Self::default();
        phrase_symbols(query, &mut |symbol| {
            if phrase.len < MAX_PHRASE_SYMBOLS {
                phrase.positions.entry(symbol.to_owned()).or_default().push(phrase.len);
                phrase.len += 1;
            }
        });
        phrase
    }

    /// The number of symbols of the query.
    pub fn len(&self) -> usize { self.len }

    pub fn is_empty(&self) -> bool { self.len == 0 }

    /// Length in symbols of the longest run of consecutive query symbols that `text` contains
    /// in the same order without gaps.
    pub fn longest(&self, text: &str) -> usize {
        if self.len == 0 { return 0; }
        // run[i]: length of the common run that ends at query symbol i and the current text
        // symbol; only the positions set for the previous text symbol are non-zero.
        let mut run = vec![0_usize; self.len];
        let (mut touched, mut next): (Vec<usize>, Vec<(usize, usize)>) = (Vec::new(), Vec::new());
        let mut best = 0;
        phrase_symbols(text, &mut |symbol| {
            next.clear();
            if let Some(positions) = self.positions.get(symbol) {
                next.extend(positions.iter().map(|&position| (position, if position > 0 { run[position - 1] } else { 0 } + 1)));
            }
            for &position in &touched { run[position] = 0; }
            touched.clear();
            for &(position, length) in &next {
                run[position] = length;
                touched.push(position);
                best = best.max(length);
            }
        });
        best
    }
}

/// Reads the stored lexicon generation of a consumer (an index that applies lexicon changes).
pub fn applied(connection: &Connection, key: &str) -> Result<Option<i64>> {
    Ok(connection.query_row("SELECT CAST(value AS INTEGER) FROM metadata WHERE key=?1", [key], |row| row.get(0)).optional()?)
}

pub fn set_applied(connection: &Connection, key: &str, value: i64) -> Result<()> {
    connection.execute("INSERT INTO metadata(key,value) VALUES(?1,?2) ON CONFLICT(key) DO UPDATE SET value=excluded.value", params![key, value.to_string()])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stems_inflections_to_shared_forms() {
        for (a, b) in [("retried", "retry"), ("retries", "retrying"), ("caused", "cause"), ("connections", "connection"), ("blocks", "block"),
            ("processes", "process"), ("updated", "updates"), ("dates", "dated"), ("making", "makes"), ("controlled", "control")] {
            assert_eq!(stem(a), stem(b), "{a} {b}");
        }
        assert_eq!(stem("is"), "is");
        assert_eq!(stem("kube"), "kube");
    }

    #[test]
    fn identifiers_are_classified_by_shape() {
        let found = |query: &str| identifiers(query).into_iter().map(|identifier| (identifier.literal, identifier.hard)).collect::<Vec<_>>();
        assert_eq!(found("GW-1002 是什么原因"), vec![("gw-1002".into(), true)]);
        assert_eq!(found("What changed in 3.10.2?"), vec![("3.10.2".into(), true)]);
        assert_eq!(found("E0499 和 x509 的区别"), vec![("e0499".into(), true), ("x509".into(), false)]);
        assert_eq!(found("UTF-8 和 127.0.0.1"), vec![("127.0.0.1".into(), true), ("utf-8".into(), false)]);
        assert_eq!(found("kube-proxy and nginx.conf, e.g. foo"), vec![("kube-proxy".into(), false), ("nginx.conf".into(), false)]);
        assert_eq!(found("ERR-42: max_connections."), vec![("err-42".into(), false), ("max_connections".into(), true)]);
        assert_eq!(found("error 137 at 0.5 percent"), vec![("0.5".into(), false)]);
        assert!(found("plain words, P99 is soft").iter().all(|(literal, hard)| literal == "p99" && !hard));
        // The Chinese colon and full stop separate words; the ASCII colon still joins them.
        assert!(found("Rust 截取中文字符串 panic：byte index is not a char boundary").is_empty());
        assert!(found("检查 config。log 文件").is_empty());
        assert_eq!(found("连接 localhost:8080 失败"), vec![("localhost:8080".into(), false)]);
        let phrases: Vec<String> = analyze(&Lexicon::default(), "panic：byte index").units.iter().map(Unit::phrase).collect();
        assert_eq!(phrases, vec!["\"panic\"", "\"byte\"", "\"index\""]);
    }

    #[test]
    fn identifiers_match_whole_words_only() {
        assert!(contains_identifier("see 3.10.2.", "3.10.2"));
        assert!(!contains_identifier("see 13.10.25", "3.10.2"));
        assert!(contains_identifier("错误码gw-1002出现", "gw-1002"));
        assert!(!contains_identifier("e05021", "e0502"));
    }

    #[test]
    fn queries_keep_identifiers_whole_and_drop_question_words() {
        let lexicon = Lexicon::default();
        let analysis = analyze(&lexicon, "What changed in 3.10.2 for kube-proxy?");
        let phrases: Vec<String> = analysis.units.iter().map(Unit::phrase).collect();
        assert_eq!(phrases, vec!["\"3 10 2\"", "\"kube proxi\"", "\"chang\""]);
        // The legacy BM25 correction scores every token of an identifier phrase on its own.
        assert_eq!(analysis.any_token_expression(), "\"3\" OR \"10\" OR \"2\" OR \"kube\" OR \"proxi\" OR \"chang\"");
        assert_eq!(analyze(&lexicon, "怎么设置 LimitNOFILE").all_expression(), "\"设置\" AND \"limitnofil\"");
        assert!(analyze(&lexicon, "what is it").units.is_empty());
        assert_eq!(analyze(&lexicon, "what is it").all_expression(), "\"what\" AND \"is\" AND \"it\"");
    }

    #[test]
    fn phrases_match_consecutive_symbols_across_punctuation_and_inflection() {
        let phrase = Phrase::new("客户端提示“非法的会话请求”怎么办");
        assert_eq!(phrase.len(), 15);
        assert_eq!(phrase.longest("日志里出现 非法的 会话请求，随后断开"), 7);
        assert_eq!(phrase.longest("会话请求非法"), 4);
        assert_eq!(phrase.longest("提示内容"), 2);
        assert_eq!(phrase.longest(""), 0);
        // Repeated symbols restart the run instead of extending a stale one.
        assert_eq!(Phrase::new("a a a").longest("a a b a a a a"), 3);
        assert_eq!(Phrase::new("的的的").longest("的的x的"), 2);
        // Words are lowercased and stemmed like the full-text index; punctuation is ignored.
        let english = Phrase::new("Connection refused while uploading files");
        assert_eq!(english.longest("the CONNECTIONS were refused, while upload of files..."), 3);
        assert_eq!(english.longest("connection-refused"), 2);
        assert_eq!(Phrase::new(&"字".repeat(500)).len(), MAX_PHRASE_SYMBOLS);
        assert!(Phrase::new("“”？！").is_empty());
    }

    #[test]
    fn compounds_match_the_one_word_and_the_two_word_spelling() {
        let lexicon = Lexicon::default();
        let indexed: HashSet<Vec<String>> = [&["rollback"][..], &["roll"], &["back"], &["roll", "back"], &["user"], &["name"], &["user", "name"],
            &["releas"], &["timeout"], &["time"], &["out"], &["login"], &["log"]].iter().map(|tokens| tokens.iter().map(|token| token.to_string()).collect()).collect();
        let units = |query: &str| {
            let mut analysis = analyze(&lexicon, query);
            compounds(&mut analysis, query, &mut |tokens| Ok(indexed.contains(tokens))).unwrap();
            analysis.units.iter().map(Unit::phrase).collect::<Vec<_>>()
        };
        assert_eq!(units("how do I roll back a release?"), vec!["(\"roll back\" OR \"rollback\")", "\"releas\""]);
        assert_eq!(units("Rollback the release"), vec!["(\"rollback\" OR \"roll back\")", "\"releas\""]);
        assert_eq!(units("where is the username"), vec!["(\"usernam\" OR \"user name\")"]);
        assert_eq!(units("request time out"), vec!["\"request\"", "(\"time out\" OR \"timeout\")"]);
        // Not across punctuation, not when the joined word is not indexed, and a split needs
        // its two words as a phrase in the index, not only each word.
        assert_eq!(units("roll, back"), vec!["\"roll\"", "\"back\""]);
        assert_eq!(units("back roll"), vec!["\"back\"", "\"roll\""]);
        assert_eq!(units("backroll"), vec!["\"backrol\""]);
        // Stopwords and identifiers are left alone.
        assert_eq!(units("log in"), vec!["\"log\""]);
        assert_eq!(units("roll-back of 3.10.2"), vec!["\"roll back\"", "\"3 10 2\""]);
        // At most MAX_SPLIT_WORDS words are tried for splitting.
        let long = format!("{} username", ["alpha", "bravo", "charlie", "delta", "echoes", "foxtrot", "golfer", "hotel"].join(" "));
        assert_eq!(units(&long).last().unwrap(), "\"usernam\"");
        // Every form of a unit is found in analysed text.
        let unit = &analyze(&lexicon, "x").units[0];
        assert!(unit.found_in(&["x"]) && !unit.found_in(&["y"]));
        let compound = Unit { tokens: vec!["roll".into(), "back".into()], alternatives: vec![vec!["rollback".into()]], ..Default::default() };
        assert!(compound.found_in(&["a", "rollback"]) && compound.found_in(&["roll", "back"]) && !compound.found_in(&["back", "roll"]));
    }

    #[test]
    fn lexicon_terms_stay_whole_and_keep_their_pieces_in_the_index() {
        let lexicon = Lexicon::from_terms(1, ["知书桌面".to_owned()]);
        let index = index_text(&lexicon, "打开知书桌面以后");
        assert!(index.split(' ').any(|token| token == "知书桌面"), "{index}");
        assert!(index.split(' ').any(|token| token == "桌面"), "{index}");
        let query = query_tokens(&lexicon, "知书桌面怎么用");
        assert!(query.contains(&"知书桌面".to_owned()) && !query.contains(&"桌面".to_owned()), "{query:?}");
    }
}
