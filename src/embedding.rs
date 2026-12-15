use std::{fs::File, io::{Read, Write}, path::{Path, PathBuf}, sync::{Arc, Mutex, Weak}, time::Duration};
use fastembed::{OutputKey, Pooling, SingleBatchOutput};
use ndarray::Array2;
use ort::{session::{RunOptions, Session, builder::GraphOptimizationLevel}, value::Value};
use sha2::{Digest, Sha256};
use tokenizers::{AddedToken, PaddingParams, PaddingStrategy, Tokenizer};
use crate::{error::{Error, Result}, model::{EmbeddedChunk, ExperienceInput}, onnx, store::validate_vector};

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

/// The tokenizer of the pinned model, shared by the embedding models of one process: the
/// multilingual vocabulary takes about 250 MB, as much as the rest of a model without its
/// word-embedding table. It is loaded by the first model that needs it and dropped with
/// the last one.
#[derive(Default)]
pub struct SharedTokenizer(Mutex<Weak<Tokenizer>>);

impl SharedTokenizer {
    fn get(&self, directory: &Path) -> Result<Arc<Tokenizer>> {
        // Held while loading, so that two models starting together load one tokenizer.
        let mut slot = self.0.lock().map_err(|_| Error::Internal("Tokenizer lock poisoned".into()))?;
        if let Some(tokenizer) = slot.upgrade() { return Ok(tokenizer); }
        let tokenizer = Arc::new(load_tokenizer(directory)?);
        *slot = Arc::downgrade(&tokenizer);
        Ok(tokenizer)
    }
}

/// The output precedence of fastembed's text embeddings (`OUTPUT_TYPE_PRECEDENCE`, which
/// fastembed does not export).
const OUTPUTS: &[OutputKey] = &[OutputKey::OnlyOne, OutputKey::ByName("text_embeds"), OutputKey::ByName("last_hidden_state"),
    OutputKey::ByName("sentence_embedding")];

/// Size of the pinned onnx/model.onnx (see `MODEL_FILES`).
const MODEL_BYTES: u64 = 470_268_510;

/// How `Embedder::load_with` loads the model.
#[derive(Clone, Copy)]
pub struct LoadOptions {
    /// The initializer ONNX Runtime maps from model.onnx instead of copying it into its own
    /// memory (by default the word-embedding table), or None to copy the whole model. When
    /// the file does not have the expected layout the model is copied, with a log line.
    pub mapped_table: Option<&'static onnx::Table>,
    /// Whether ONNX Runtime hands its working memory back after every inference instead of
    /// keeping it for the next one. Batches of long passages leave about 200 MB in ONNX
    /// Runtime's arena otherwise; shrinking costs well under 1% of the inference time, while
    /// short queries keep their arena small anyway.
    pub shrink_arena: bool,
}

impl Default for LoadOptions {
    fn default() -> Self { Self { mapped_table: Some(&onnx::WORD_EMBEDDINGS), shrink_arena: false } }
}

/// The pinned embedding model. It computes exactly what fastembed 7.1.1's `TextEmbedding`
/// computed for it (mean pooling, L2 normalisation, the same tokenizer settings and ONNX
/// Runtime session options), but owns its parts, so that models can share a tokenizer and
/// ONNX Runtime can map the word-embedding table from the model file.
pub struct Embedder {
    tokenizer: Arc<Tokenizer>,
    session: Session,
    /// Whether the model takes `token_type_ids` as an input.
    token_type_ids: bool,
    /// Whether ONNX Runtime maps the word-embedding table from model.onnx.
    mapped: bool,
    /// Run options that shrink the CPU arena after each inference (`LoadOptions::shrink_arena`).
    shrink: Option<RunOptions>,
}

impl Embedder {
    pub fn load(directory: &Path) -> Result<Self> { Self::load_with(directory, &SharedTokenizer::default(), LoadOptions::default()) }

    /// Loads the model with the tokenizer `tokenizer` holds, loading that first if needed.
    pub fn load_with(directory: &Path, tokenizer: &SharedTokenizer, options: LoadOptions) -> Result<Self> {
        verify_model(directory)?;
        let path = directory.join("onnx/model.onnx");
        // SAFETY: a read-only mapping, alive only while the session is built. The model files
        // are replaced by rename (`install_model`), never rewritten in place: a file truncated
        // under a running process would make its reads fault (see docs/server.md).
        let model = unsafe { memmap2::Mmap::map(&File::open(&path)?)? };
        let mut session = None;
        if let Some(table) = options.mapped_table {
            match external_model(&model, &path, table) {
                Ok((proto, folder)) => match session_builder().and_then(|builder| builder
                    .with_config_entry("session.model_external_initializers_file_folder_path", folder).map_err(|error| unavailable(error.into()))?
                    .commit_from_memory(&proto).map_err(unavailable)) {
                    Ok(built) => session = Some(built),
                    Err(error) => eprintln!("Embedding model: {} copied into memory, ONNX Runtime did not load it mapped: {error}", table.name),
                },
                Err(reason) => eprintln!("Embedding model: {} copied into memory, model.onnx is not laid out as expected: {reason}", table.name),
            }
        }
        let mapped = session.is_some();
        let session = match session { Some(session) => session, None => session_builder()?.commit_from_memory(&model).map_err(unavailable)? };
        let token_type_ids = session.inputs().iter().any(|input| input.name() == "token_type_ids");
        let shrink = if options.shrink_arena {
            let mut run = RunOptions::new().map_err(unavailable)?;
            run.set("memory.enable_memory_arena_shrinkage", "cpu:0").map_err(unavailable)?;
            Some(run)
        } else { None };
        Ok(Self { tokenizer: tokenizer.get(directory)?, session, token_type_ids, mapped, shrink })
    }

    /// Whether ONNX Runtime maps the word-embedding table from model.onnx rather than
    /// holding a copy (see `LoadOptions`).
    pub fn word_table_mapped(&self) -> bool { self.mapped }

    /// Embeds `texts` in batches of `batch_size`, as fastembed's `TextEmbedding::embed` did:
    /// each batch padded to its longest text, mean-pooled over the attention mask, and
    /// L2-normalised.
    fn embed(&mut self, texts: Vec<String>, batch_size: usize) -> Result<Vec<Vec<f32>>> {
        let internal = |error: &dyn std::fmt::Display| Error::Internal(error.to_string());
        let mut vectors = Vec::with_capacity(texts.len());
        for batch in texts.chunks(batch_size) {
            let encodings = self.tokenizer.encode_batch(batch.iter().map(String::as_str).collect::<Vec<_>>(), true).map_err(|error| internal(&error))?;
            let length = encodings.first().ok_or_else(|| Error::Internal("Empty embedding batch".into()))?.len();
            let shape = (encodings.len(), length);
            let mut ids = Vec::with_capacity(shape.0 * shape.1);
            let mut mask = Vec::with_capacity(shape.0 * shape.1);
            let mut types = Vec::with_capacity(shape.0 * shape.1);
            for encoding in &encodings {
                ids.extend(encoding.get_ids().iter().map(|&id| id as i64));
                mask.extend(encoding.get_attention_mask().iter().map(|&bit| bit as i64));
                types.extend(encoding.get_type_ids().iter().map(|&kind| kind as i64));
            }
            let array = |values: Vec<i64>| Array2::from_shape_vec(shape, values).map_err(|error| internal(&error));
            let attention_mask = array(mask)?;
            let mut inputs = ort::inputs![
                "input_ids" => Value::from_array(array(ids)?).map_err(|error| internal(&error))?,
                "attention_mask" => Value::from_array(attention_mask.clone()).map_err(|error| internal(&error))?,
            ];
            if self.token_type_ids { inputs.push(("token_type_ids".into(), Value::from_array(array(types)?).map_err(|error| internal(&error))?.into())); }
            let outputs = match &self.shrink { Some(run) => self.session.run_with_options(inputs, run), None => self.session.run(inputs) }
                .map_err(|error| internal(&error))?.into_iter().map(|(name, value)| (name.to_string(), value)).collect();
            let pooled = SingleBatchOutput { outputs, attention_mask_array: attention_mask }
                .select_and_pool_output(&OUTPUTS, Some(Pooling::Mean)).map_err(|error| internal(&error))?;
            for row in pooled.rows() {
                vectors.push(normalize(row.as_slice().ok_or_else(|| Error::Internal("Failed to convert array row to slice".into()))?));
            }
        }
        Ok(vectors)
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
        let encoding = self.tokenizer.encode(text.as_str(), false).map_err(|e| Error::Internal(e.to_string()))?;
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
        let mut embeddings = self.embed(vec![text],1)?;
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
        let encoding = self.tokenizer.encode(input.body.as_str(),false).map_err(|e| Error::Internal(e.to_string()))?;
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
        let vectors = self.embed(texts,8)?;
        if vectors.len() != ranges.len() { return Err(Error::Internal("Model returned an incorrect chunk count".into())); }
        ranges.into_iter().zip(vectors).map(|((start,end),vector)| {
            validate_vector(&vector)?;
            Ok(EmbeddedChunk { start,end,vector })
        }).collect()
    }

    fn token_count(&self, text: &str) -> Result<usize> {
        // The tokenizer pads to the batch's longest text, so a single encoding has
        // no extra padding. Avoid copying the large multilingual vocabulary per call.
        Ok(self.tokenizer.encode(text,true).map_err(|e| Error::Internal(e.to_string()))?.len())
    }

    #[cfg(feature = "server")]
    pub fn passage_ranges(&self, title: &str, text: &str) -> Result<Vec<(usize, usize)>> {
        let prefix = self.passage_prefix(title)?;
        let budget = 448 - self.token_count(&prefix)?;
        let encoding = self.tokenizer.encode(text, false).map_err(|error| Error::Internal(error.to_string()))?;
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
        let vectors = self.embed(inputs, 4)?;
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

fn unavailable(error: ort::Error) -> Error { Error::ModelUnavailable(error.to_string()) }

/// The ONNX Runtime session options fastembed 7.1.1 used for the model.
fn session_builder() -> Result<ort::session::builder::SessionBuilder> {
    Session::builder().map_err(unavailable)?
        .with_optimization_level(GraphOptimizationLevel::Level3).map_err(|error| unavailable(error.into()))?
        .with_intra_threads(2).map_err(|error| unavailable(error.into()))?
        .with_config_entry("session.intra_op.allow_spinning", "0").map_err(|error| unavailable(error.into()))?
        .with_config_entry("session.inter_op.allow_spinning", "0").map_err(|error| unavailable(error.into()))
}

/// The model at `path` with `table` as external data in the same file, and the folder ONNX
/// Runtime resolves that file in; or why the file is not laid out as expected.
fn external_model(model: &[u8], path: &Path, table: &onnx::Table) -> std::result::Result<(Vec<u8>, String), String> {
    if model.len() as u64 != MODEL_BYTES { return Err(format!("{} bytes, expected {MODEL_BYTES}", model.len())); }
    let (Some(folder), Some(name)) = (path.parent().and_then(Path::to_str), path.file_name().and_then(|name| name.to_str())) else {
        return Err("the model path is not UTF-8".into());
    };
    Ok((onnx::external_table(model, name, table)?, folder.to_owned()))
}

/// The tokenizer as fastembed 7.1.1's `load_tokenizer` set it up for a 512-token model,
/// without truncation: callers check the model window themselves.
fn load_tokenizer(directory: &Path) -> Result<Tokenizer> {
    let json = |name: &str| -> Result<serde_json::Value> {
        serde_json::from_slice(&std::fs::read(directory.join(name))?).map_err(|error| Error::ModelUnavailable(format!("{name}: {error}")))
    };
    let (config, special_tokens, tokenizer_config) = (json("config.json")?, json("special_tokens_map.json")?, json("tokenizer_config.json")?);
    let invalid = |error: &dyn std::fmt::Display| Error::ModelUnavailable(format!("tokenizer: {error}"));
    let mut tokenizer = Tokenizer::from_bytes(std::fs::read(directory.join("tokenizer.json"))?).map_err(|error| invalid(&error))?;
    let pad_token = tokenizer_config["pad_token"].as_str().or_else(|| tokenizer_config["pad_token"]["content"].as_str())
        .ok_or_else(|| invalid(&"tokenizer_config.json has no pad_token"))?.to_owned();
    let pad_id = config["pad_token_id"].as_u64().map(|id| id as u32).or_else(|| tokenizer.token_to_id(&pad_token)).unwrap_or(0);
    tokenizer.with_padding(Some(PaddingParams { strategy: PaddingStrategy::BatchLongest, pad_token, pad_id, ..Default::default() }));
    tokenizer.with_truncation(None).map_err(|error| invalid(&error))?;
    if let serde_json::Value::Object(tokens) = special_tokens {
        for value in tokens.values() {
            let token = if let Some(content) = value.as_str() {
                AddedToken { content: content.into(), special: true, ..Default::default() }
            } else if let (Some(content), Some(single_word), Some(lstrip), Some(rstrip), Some(normalized)) = (value["content"].as_str(),
                value["single_word"].as_bool(), value["lstrip"].as_bool(), value["rstrip"].as_bool(), value["normalized"].as_bool()) {
                AddedToken { content: content.into(), special: true, single_word, lstrip, rstrip, normalized }
            } else { continue };
            tokenizer.add_special_tokens([token]).map_err(|error| invalid(&error))?;
        }
    }
    Ok(tokenizer)
}

/// fastembed 7.1.1's `normalize`, operation for operation.
fn normalize(vector: &[f32]) -> Vec<f32> {
    let norm = (vector.iter().map(|value| value * value).sum::<f32>()).sqrt();
    let epsilon = 1e-12;
    vector.iter().map(|&value| value / (norm + epsilon)).collect()
}

pub fn offline_path(path: Option<PathBuf>) -> Result<Option<PathBuf>> {
    path.map(|p| p.canonicalize().map_err(Error::from)).transpose()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A model directory with only a tiny word-level tokenizer and the JSON files beside it.
    fn tokenizer_directory() -> tempfile::TempDir {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("tokenizer.json"), br#"{"version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null, "decoder": null,
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": {"[UNK]": 0, "[PAD]": 1, "hello": 2, "<mask>": 3}}}"#).unwrap();
        std::fs::write(directory.path().join("config.json"), br#"{"pad_token_id": 1}"#).unwrap();
        std::fs::write(directory.path().join("tokenizer_config.json"), br#"{"model_max_length": 512, "pad_token": "[PAD]"}"#).unwrap();
        std::fs::write(directory.path().join("special_tokens_map.json"), br#"{"pad_token": "[PAD]",
            "mask_token": {"content": "<mask>", "single_word": false, "lstrip": true, "rstrip": false, "normalized": false}}"#).unwrap();
        directory
    }

    #[test]
    fn models_share_one_tokenizer_until_the_last_drops_it() {
        let directory = tokenizer_directory();
        let shared = SharedTokenizer::default();
        let first = shared.get(directory.path()).unwrap();
        let second = shared.get(directory.path()).unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        let weak = Arc::downgrade(&first);
        drop((first, second));
        assert!(weak.upgrade().is_none(), "the shared slot must not keep the tokenizer alive");
        let again = shared.get(directory.path()).unwrap();
        assert_eq!(Arc::strong_count(&again), 1, "a new tokenizer is loaded after the last model dropped the old one");
    }

    #[test]
    fn tokenizer_pads_batches_to_the_longest_text_without_truncation() {
        let directory = tokenizer_directory();
        let tokenizer = load_tokenizer(directory.path()).unwrap();
        let batch = tokenizer.encode_batch(vec!["hello", "hello hello hello"], true).unwrap();
        assert_eq!(batch[0].get_ids(), &[2, 1, 1]);
        assert_eq!(batch[0].get_attention_mask(), &[1, 0, 0]);
        assert_eq!(batch[1].get_ids(), &[2, 2, 2]);
        let long = vec!["hello"; 600].join(" ");
        assert_eq!(tokenizer.encode(long.as_str(), true).unwrap().len(), 600);
        assert!(tokenizer.get_added_vocabulary().is_special_token("<mask>"));
    }

    #[test]
    fn a_model_file_of_another_size_is_not_mapped() {
        let error = external_model(&[0; 64], Path::new("model/onnx/model.onnx"), &onnx::WORD_EMBEDDINGS).unwrap_err();
        assert!(error.contains("64 bytes"), "{error}");
    }

    #[test]
    fn normalize_scales_to_unit_length_and_keeps_zero() {
        let vector = normalize(&[3.0, -4.0]);
        assert!((vector[0] - 0.6).abs() < 1e-6 && (vector[1] + 0.8).abs() < 1e-6);
        assert_eq!(normalize(&[0.0, 0.0]), vec![0.0, 0.0]);
    }
}
