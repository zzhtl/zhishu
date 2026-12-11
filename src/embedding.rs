use std::{fs::File, io::{Read, Write}, path::{Path, PathBuf}, time::Duration};
use fastembed::{InitOptionsUserDefined, Pooling, TextEmbedding, TokenizerFiles, UserDefinedEmbeddingModel};
use sha2::{Digest, Sha256};
use crate::{error::{Error, Result}, model::{EmbeddedChunk, ExperienceInput}, store::validate_vector};

pub const MODEL_REVISION: &str = "614241f622f53c4eeff9890bdc4f31cfecc418b3";
pub const FINGERPRINT: &str = "multilingual-e5-small:614241f622f53c4eeff9890bdc4f31cfecc418b3:fp32:mean:l2:passage-title-context:448:64:v1";
// Calibrated and evaluated by examples/evaluate.rs; see assets/retrieval-fixtures.json.
pub const THRESHOLD: f64 = 0.88;
pub const ASCII_THRESHOLD: f64 = 0.747;
pub const LEXICAL_BONUS: f64 = 0.05;
pub const CANDIDATE_WINDOW: f64 = 0.01;
pub const RETRIEVAL_POLICY: &str = "e5-hybrid-exact-v3";
/// Passage prefix of the unified index: 1 embedded the title (documents) or the title and
/// applicability (experiences); 2 adds the heading path or page and the experience tags.
pub const VECTOR_POLICY: i64 = 2;

/// Share of non-Latin text units at or above which the stricter threshold applies.
pub const NON_LATIN_SHARE: f64 = 0.3;

/// Chooses the semantic gate from the query's script mix, not from whether every byte is
/// ASCII: one curly apostrophe, full-width question mark or dash must not move an English
/// question onto the stricter gate calibrated for Chinese text.
pub fn threshold(query: &str) -> f64 { if latin(query) { ASCII_THRESHOLD } else { THRESHOLD } }

/// Whether text counts as Latin script for threshold selection: non-Latin units stay
/// below `NON_LATIN_SHARE`; text without letters is Latin when it is ASCII.
pub fn latin(text: &str) -> bool {
    let normalized = normalize_punctuation(text);
    let (latin, other) = script_units(&normalized);
    if latin + other == 0 { return normalized.is_ascii(); }
    (other as f64 / (latin + other) as f64) < NON_LATIN_SHARE
}

/// Maps full-width ASCII forms, curly quotes, dashes and common CJK punctuation to ASCII.
pub fn normalize_punctuation(text: &str) -> String {
    text.chars().map(|character| match character {
        '\u{FF01}'..='\u{FF5E}' => char::from_u32(character as u32 - 0xFEE0).unwrap_or(character),
        '\u{3000}' => ' ',
        '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}' | '\u{2032}' => '\'',
        '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{201F}' | '\u{2033}' | '\u{300C}' | '\u{300D}' | '\u{300E}' | '\u{300F}' => '"',
        '\u{2010}'..='\u{2015}' | '\u{2212}' => '-',
        '\u{3002}' => '.',
        '\u{3001}' => ',',
        '\u{2026}' => '.',
        other => other,
    }).collect()
}

/// Counts Latin words and non-Latin units. A Han, kana or Hangul character carries about
/// as much meaning as a Latin word, so each is one unit; other scripts count per word.
fn script_units(text: &str) -> (usize, usize) {
    #[derive(PartialEq)]
    enum Run { None, Latin, Other }
    let (mut latin, mut other, mut run) = (0, 0, Run::None);
    for character in text.chars() {
        let syllabic = matches!(character, '\u{1100}'..='\u{11FF}' | '\u{3040}'..='\u{30FF}' | '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}' | '\u{AC00}'..='\u{D7AF}' | '\u{F900}'..='\u{FAFF}' | '\u{20000}'..='\u{2FFFF}');
        let next = if syllabic { other += 1; Run::None }
            else if character.is_ascii_alphanumeric() || (character.is_alphabetic()
                && matches!(character, '\u{00C0}'..='\u{024F}' | '\u{1E00}'..='\u{1EFF}')) {
                if run != Run::Latin { latin += 1; }
                Run::Latin
            } else if character.is_alphanumeric() {
                if run != Run::Other { other += 1; }
                Run::Other
            } else { Run::None };
        run = next;
    }
    (latin, other)
}

pub struct ModelFile { pub path: &'static str, pub sha256: &'static str }
pub const MODEL_FILES: &[ModelFile] = &[
    ModelFile { path: "onnx/model.onnx", sha256: "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665" },
    ModelFile { path: "tokenizer.json", sha256: "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39" },
    ModelFile { path: "config.json", sha256: "69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959" },
    ModelFile { path: "special_tokens_map.json", sha256: "d05497f1da52c5e09554c0cd874037a083e1dc1b9cfd48034d1c717f1afc07a7" },
    ModelFile { path: "tokenizer_config.json", sha256: "a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b" },
];

pub fn verify_model(directory: &Path) -> Result<()> {
    for file in MODEL_FILES {
        let path = directory.join(file.path);
        let hash = hash_file(&path).map_err(|e| Error::ModelUnavailable(format!("{}: {e}",path.display())))?;
        if hash != file.sha256 {
            return Err(Error::ModelMismatch(format!("Model checksum mismatch: {}",path.display())));
        }
    }
    Ok(())
}

pub fn model_present(directory: &Path) -> bool {
    MODEL_FILES.iter().all(|f| directory.join(f.path).is_file())
}

/// Downloads only pinned, checksum-verified files. Search and writes never use the network.
pub fn install_model(directory: &Path, offline: Option<&Path>) -> Result<()> {
    std::fs::create_dir_all(directory.join("onnx"))?;
    let lock = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(directory.join("install.lock"))?;
    fs2::FileExt::lock_exclusive(&lock)?;
    let client = reqwest::blocking::Client::builder().connect_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs(1200)).build().map_err(|e| Error::Unavailable(e.to_string()))?;
    for file in MODEL_FILES {
        let target = directory.join(file.path);
        if hash_file(&target).ok().as_deref() == Some(file.sha256) { continue; }
        let temporary = target.with_extension("download");
        if let Some(source) = offline {
            std::fs::copy(source.join(file.path), &temporary)?;
        } else {
            eprintln!("Downloading pinned model file: {}",file.path);
            let url = format!("https://huggingface.co/intfloat/multilingual-e5-small/resolve/{MODEL_REVISION}/{}",file.path);
            let mut response = client.get(url).send().and_then(|r| r.error_for_status())
                .map_err(|e| Error::Unavailable(format!("Model download failed: {e}; an offline import is supported")))?;
            let mut output = File::create(&temporary)?;
            std::io::copy(&mut response, &mut output)?;
            output.flush()?;
            output.sync_all()?;
        }
        if hash_file(&temporary)? != file.sha256 {
            return Err(Error::ModelMismatch(format!("Downloaded/imported file has incorrect checksum: {}",file.path)));
        }
        // Windows rename cannot replace an existing file. An invalid target is safe to remove:
        // the verified replacement remains available and no active model is modified in memory.
        if target.exists() { std::fs::remove_file(&target)?; }
        std::fs::rename(&temporary, &target)?;
    }
    verify_model(directory)
}

pub fn hash_file(path: &Path) -> Result<String> {
    let mut input = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0_u8; 1024 * 1024];
    loop {
        let count = input.read(&mut buffer)?;
        if count == 0 { break; }
        hasher.update(&buffer[..count]);
    }
    Ok(format!("{:x}",hasher.finalize()))
}

pub struct Embedder { model: TextEmbedding }

impl Embedder {
    pub fn load(directory: &Path) -> Result<Self> {
        verify_model(directory)?;
        let files = TokenizerFiles {
            tokenizer_file: std::fs::read(directory.join("tokenizer.json"))?,
            config_file: std::fs::read(directory.join("config.json"))?,
            special_tokens_map_file: std::fs::read(directory.join("special_tokens_map.json"))?,
            tokenizer_config_file: std::fs::read(directory.join("tokenizer_config.json"))?,
        };
        let user_model = UserDefinedEmbeddingModel::new(std::fs::read(directory.join("onnx/model.onnx"))?,files).with_pooling(Pooling::Mean);
        let mut model = TextEmbedding::try_new_from_user_defined(user_model,
            InitOptionsUserDefined::new().with_max_length(512).with_intra_threads(2)
                .with_session_config("session.intra_op.allow_spinning","0")
                .with_session_config("session.inter_op.allow_spinning","0"))
            .map_err(|e| Error::ModelUnavailable(e.to_string()))?;
        model.tokenizer.with_truncation(None).map_err(|e| Error::Internal(e.to_string()))?;
        Ok(Self { model })
    }

    pub fn query(&mut self, query: &str) -> Result<Vec<f32>> {
        let text = format!("query: {query}");
        if self.token_count(&text)? > 512 {
            return Err(Error::Invalid("Query exceeds the model's 512-token window; shorten the query".into()));
        }
        self.embed_query(text)
    }

    /// Embeds at most the model's 512-token window. Returns the vector and the number of
    /// query bytes it covers, which is smaller than `query.len()` when the query was cut.
    pub fn query_prefix(&mut self, query: &str) -> Result<(Vec<f32>, usize)> {
        const PREFIX: &str = "query: ";
        let text = format!("{PREFIX}{query}");
        if self.token_count(&text)? <= 512 { return Ok((self.embed_query(text)?, query.len())); }
        let encoding = self.model.tokenizer.encode(text.as_str(), false).map_err(|e| Error::Internal(e.to_string()))?;
        let offsets = encoding.get_offsets();
        // Two positions are reserved for the special tokens the model adds.
        let mut keep = offsets.len().min(510);
        loop {
            let mut end = offsets.get(keep.saturating_sub(1)).map_or(PREFIX.len(), |offset| offset.1).clamp(PREFIX.len(), text.len());
            while !text.is_char_boundary(end) { end -= 1; }
            let prefix = &text[..end];
            if self.token_count(prefix)? <= 512 || keep <= 1 { return Ok((self.embed_query(prefix.to_owned())?, end - PREFIX.len())); }
            keep -= 8.min(keep - 1);
        }
    }

    fn embed_query(&mut self, text: String) -> Result<Vec<f32>> {
        let mut embeddings = self.model.embed(vec![text],Some(1)).map_err(|e| Error::Internal(e.to_string()))?;
        let vector = embeddings.pop().ok_or_else(|| Error::Internal("Model returned no query vector".into()))?;
        validate_vector(&vector)?;
        Ok(vector)
    }

    pub fn document(&mut self, input: &ExperienceInput) -> Result<Vec<EmbeddedChunk>> {
        input.validate()?;
        let prefix = format!("passage: {}\n{}\n",input.title,input.applicability);
        let overhead = self.token_count(&prefix)?;
        if overhead > 192 {
            return Err(Error::Invalid("Title and applicability exceed 192 model tokens; move detail into body".into()));
        }
        let encoding = self.model.tokenizer.encode(input.body.as_str(),false).map_err(|e| Error::Internal(e.to_string()))?;
        let offsets = encoding.get_offsets();
        if offsets.is_empty() { return Err(Error::Invalid("Body contains no indexable tokens".into())); }
        let budget = 448 - overhead;
        let mut ranges = Vec::new();
        let mut texts = Vec::new();
        let mut index = 0;
        while index < offsets.len() {
            let stop = (index + budget).min(offsets.len());
            let mut start = if index == 0 { 0 } else { offsets[index].0 };
            let mut end = if stop == offsets.len() { input.body.len() } else { offsets[stop-1].1 };
            while start > 0 && !input.body.is_char_boundary(start) { start -= 1; }
            while end < input.body.len() && !input.body.is_char_boundary(end) { end += 1; }
            let text = format!("{prefix}{}", &input.body[start..end]);
            if self.token_count(&text)? > 512 {
                return Err(Error::Invalid("Chunk exceeds model window after tokenization; shorten title/applicability".into()));
            }
            texts.push(text);
            ranges.push((start,end));
            if stop == offsets.len() { break; }
            index = stop - 64;
        }
        let vectors = self.model.embed(texts,Some(8)).map_err(|e| Error::Internal(e.to_string()))?;
        if vectors.len() != ranges.len() { return Err(Error::Internal("Model returned an incorrect chunk count".into())); }
        ranges.into_iter().zip(vectors).map(|((start,end),vector)| {
            validate_vector(&vector)?;
            Ok(EmbeddedChunk { start,end,vector })
        }).collect()
    }

    fn token_count(&self, text: &str) -> Result<usize> {
        // The pinned fastembed tokenizer uses BatchLongest, so a single encoding has
        // no extra padding. Avoid copying the large multilingual vocabulary per call.
        Ok(self.model.tokenizer.encode(text,true).map_err(|e| Error::Internal(e.to_string()))?.len())
    }

    #[cfg(feature = "server")]
    pub fn passage_ranges(&self, title: &str, text: &str) -> Result<Vec<(usize, usize)>> {
        let prefix = self.passage_prefix(title)?;
        let budget = 448 - self.token_count(&prefix)?;
        let encoding = self.model.tokenizer.encode(text, false).map_err(|error| Error::Internal(error.to_string()))?;
        let offsets = encoding.get_offsets();
        let mut ranges = Vec::new();
        let mut index = 0;
        while index < offsets.len() {
            let stop = (index + budget).min(offsets.len());
            let mut start = if index == 0 { 0 } else { offsets[index].0 };
            let mut end = if stop == offsets.len() { text.len() } else { offsets[stop - 1].1 };
            while start > 0 && !text.is_char_boundary(start) { start -= 1; }
            while end < text.len() && !text.is_char_boundary(end) { end += 1; }
            if start < end { ranges.push((start, end)); }
            if stop == offsets.len() { break; }
            index = stop - 64;
        }
        Ok(ranges)
    }

    /// Embeds unified-index passages with their title and context (see `passage_input`).
    #[cfg(feature = "server")]
    pub fn passages(&mut self, inputs: Vec<String>) -> Result<Vec<Vec<f32>>> {
        let count = inputs.len();
        for input in &inputs {
            if self.token_count(input)? > 512 { return Err(Error::Invalid("Document chunk exceeds model token window".into())); }
        }
        let vectors = self.model.embed(inputs, Some(4)).map_err(|error| Error::Internal(error.to_string()))?;
        if vectors.len() != count { return Err(Error::Internal("Model returned an incorrect chunk count".into())); }
        for vector in &vectors { validate_vector(vector)?; }
        Ok(vectors)
    }

    /// Model input of a unified-index passage, and whether its prefix differs from the
    /// policy 1 prefix (which embedded no context). A document passage gets its title (at
    /// most 128 tokens) and its heading path (at most 64 tokens, outer headings dropped
    /// first) or PDF page; an experience passage gets its title and applicability as the
    /// legacy store embeds them, then its tags within the 192-token prefix limit. Context
    /// is shortened until the input fits the model window; the passage text never is.
    #[cfg(feature = "server")]
    pub fn passage_input(&self, title: &str, context: &PassageContext<'_>, text: &str) -> Result<(String, bool)> {
        let (base, mut parts, separator, budget) = match context {
            PassageContext::Document { path, page } => {
                let parts: Vec<String> = if path.is_empty() { page.map(|page| vec![format!("page {page}")]).unwrap_or_default() } else { path.to_vec() };
                (self.passage_prefix(title)?, parts, " > ", 64)
            }
            PassageContext::Experience { applicability, tags } => {
                let base = format!("passage: {title}\n{applicability}\n");
                let budget = 64.min(192_usize.saturating_sub(self.token_count(&base)?));
                (base, tags.to_vec(), ", ", budget)
            }
        };
        let document = matches!(context, PassageContext::Document { .. });
        loop {
            let line = parts.join(separator);
            if line.is_empty() { return Ok((format!("{base}{text}"), false)); }
            let input = format!("{base}{line}\n{text}");
            // Two of the counted tokens are the special tokens around the line.
            if self.token_count(&line)? <= budget + 2 && self.token_count(&input)? <= 512 { return Ok((input, true)); }
            if parts.len() > 1 {
                // Paths keep their innermost headings, tags their first ones.
                if document { parts.remove(0); } else { parts.pop(); }
            } else if let Some(last) = parts.last_mut() {
                let keep = last.chars().count().saturating_sub(8);
                *last = last.chars().take(keep).collect();
                if last.is_empty() { parts.clear(); }
            }
        }
    }

    #[cfg(feature = "server")]
    fn passage_prefix(&self, title: &str) -> Result<String> {
        // Limit embedding metadata only; the original title and body remain intact.
        let mut title: String = title.chars().take(128).collect();
        while self.token_count(&format!("passage: {title}\n"))? > 128 { title.pop(); }
        Ok(format!("passage: {title}\n"))
    }
}

/// Context embedded between a unified-index passage's title and its text.
#[cfg(feature = "server")]
pub enum PassageContext<'a> {
    /// Markdown heading path (outermost first), or the page of a PDF passage.
    Document { path: &'a [String], page: Option<u32> },
    Experience { applicability: &'a str, tags: &'a [String] },
}

pub fn offline_path(path: Option<PathBuf>) -> Result<Option<PathBuf>> {
    path.map(|p| p.canonicalize().map_err(Error::from)).transpose()
}
