use std::{io::Read, path::Path};
use rusqlite::{OptionalExtension, params};
use crate::{embedding::Embedder, error::{Error, Result}, model::now_ms, paths::Paths};
use super::{db::KnowledgeDb, types::*};

pub struct ParsedDocument {
    pub body: String,
    pub locations: Vec<Location>,
    /// Heading path of each location of a Markdown document; empty for other formats.
    pub sections: Vec<Vec<String>>,
    pub hash: String,
    pub media_type: String,
}

pub fn enqueue(db: &KnowledgeDb, paths: &Paths, path: &Path, options: &ImportOptions) -> Result<ImportJob> {
    options.validate()?;
    let metadata = std::fs::metadata(path)?;
    if !metadata.is_file() || metadata.len() == 0 || metadata.len() > MAX_UPLOAD_BYTES {
        return Err(Error::Invalid("Import requires a nonempty regular file no larger than 50 MiB".into()));
    }
    let filename = path.file_name().ok_or_else(|| Error::Invalid("Missing filename".into()))?.to_string_lossy().into_owned();
    extension(&filename)?;
    if let (Some(id), Some(expected)) = (&options.document_id, options.if_revision) {
        let current = db.document(id, 0)?.document.revision;
        if current != expected { return Err(Error::Conflict { expected, current }); }
    }
    let pending = db.pending()?;
    if pending >= 1000 { return Err(Error::Unavailable("Import queue is full; wait for existing jobs to finish".into())); }
    let source_id = options.document_id.clone().unwrap_or_else(|| uuid::Uuid::now_v7().to_string());
    let id = uuid::Uuid::now_v7().to_string();
    let directory = paths.root.join("sources");
    std::fs::create_dir_all(&directory)?;
    let relative = format!("sources/{id}.{}", extension(&filename)?);
    let target = paths.root.join(&relative);
    let mut input = std::fs::File::open(path)?.take(MAX_UPLOAD_BYTES + 1);
    let mut temporary = tempfile::NamedTempFile::new_in(&directory)?;
    let copied = std::io::copy(&mut input, &mut temporary)?;
    if copied > MAX_UPLOAD_BYTES { return Err(Error::Invalid("File grew beyond the 50 MiB upload limit".into())); }
    temporary.as_file().sync_all()?;
    temporary.persist(&target).map_err(|error| Error::Io(error.error))?;
    let result = db.connection.execute("INSERT INTO kb_jobs(id,source_id,filename,path,options,state,created_at_ms,updated_at_ms) VALUES(?1,?2,?3,?4,?5,'queued',?6,?6)",
        params![id, source_id, filename, relative, serde_json::to_string(options)?, now_ms()]);
    if let Err(error) = result { let _ = std::fs::remove_file(target); return Err(error.into()); }
    db.jobs(Some(&id))?.pop().ok_or_else(|| Error::Internal("Queued job disappeared".into()))
}

pub fn parse(path: &Path, filename: &str) -> Result<ParsedDocument> {
    let hash = crate::embedding::hash_file(path)?;
    let extension = extension(filename)?;
    let (body, locations, media_type) = if extension == "pdf" {
        let mut pdf = pdf_extract::Document::load(path).map_err(|error| Error::Invalid(format!("PDF loading failed: {error}")))?;
        if pdf.is_encrypted() && pdf.decrypt("").is_err() { return Err(Error::Invalid("Password-protected PDFs are not supported".into())); }
        let mut body = String::new();
        let mut locations = Vec::new();
        for page in pdf.get_pages().keys() {
            let start = body.len();
            let mut bounded = BoundedText { text: &mut body };
            let mut output = pdf_extract::PlainTextOutput::new(&mut bounded);
            pdf_extract::output_doc_page(&pdf, &mut output, *page).map_err(|error| Error::Invalid(format!("PDF page {page} extraction failed (text limit 20 MiB): {error}")))?;
            if body.len() >= MAX_TEXT_BYTES { return Err(Error::Invalid("Extracted text exceeds 20 MiB".into())); }
            body.push('\n');
            locations.push(Location { page: Some(*page), section: None, start, end: body.len() });
        }
        (body, locations, "application/pdf")
    } else {
        let mut bytes = Vec::new();
        std::fs::File::open(path)?.take(MAX_TEXT_BYTES as u64 + 1).read_to_end(&mut bytes)?;
        if bytes.len() > MAX_TEXT_BYTES { return Err(Error::Invalid("Text exceeds 20 MiB".into())); }
        let body = String::from_utf8(bytes).map_err(|_| Error::Invalid("Markdown and TXT files must use UTF-8".into()))?;
        let locations = if extension == "md" || extension == "markdown" { markdown_locations(&body) }
            else { vec![Location { start: 0, end: body.len(), ..Default::default() }] };
        (body, locations, if extension == "txt" { "text/plain" } else { "text/markdown" })
    };
    if body.trim().is_empty() { return Err(Error::Invalid("No extractable text; scanned PDFs require OCR and are not supported".into())); }
    let sections = if media_type == "text/markdown" { section_paths(&body, &locations) } else { Vec::new() };
    Ok(ParsedDocument { body, locations, sections, hash, media_type: media_type.into() })
}

struct BoundedText<'a> { text: &'a mut String }
impl std::fmt::Write for BoundedText<'_> {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        if self.text.len() + text.len() > MAX_TEXT_BYTES { return Err(std::fmt::Error); }
        self.text.push_str(text);
        Ok(())
    }
}
impl pdf_extract::ConvertToFmt for &mut BoundedText<'_> {
    type Writer = Self;
    fn convert(self) -> Self::Writer { self }
}

pub fn stage(db: &mut KnowledgeDb, paths: &Paths, job: &str, parsed: ParsedDocument, model: &Embedder) -> Result<()> {
    let (source, filename, path, options): (String, String, String, String) = db.connection.query_row(
        "SELECT source_id,filename,path,options FROM kb_jobs WHERE id=?1 AND state='parsing'", [job], |row| Ok((row.get(0)?,row.get(1)?,row.get(2)?,row.get(3)?)))?;
    let options: ImportOptions = serde_json::from_str(&options)?;
    if options.document_id.is_none() && let Some(id) = duplicate_document(db, &parsed.hash, &options)? {
        db.connection.execute("UPDATE kb_jobs SET source_id=?2,state='ready',updated_at_ms=?3 WHERE id=?1", params![job, id, now_ms()])?;
        std::fs::remove_file(paths.root.join(path))?;
        return Ok(());
    }
    let title = if options.title.trim().is_empty() { filename.clone() } else { options.title.clone() };
    let version = uuid::Uuid::now_v7().to_string();
    let revision = options.if_revision.unwrap_or(0) + 1;
    let mut chunks = Vec::new();
    let mut paths = Vec::new();
    for (index, location) in parsed.locations.iter().enumerate() {
        let mut cursor = location.start;
        while cursor < location.end {
            let mut end = (cursor + 16 * 1024).min(location.end);
            while !parsed.body.is_char_boundary(end) { end -= 1; }
            // Prefer paragraph boundaries without making tokenization unbounded.
            if end < location.end && let Some(boundary) = parsed.body[cursor..end].rfind("\n\n")
                && boundary >= 4096 { end = cursor + boundary + 2; }
            for (start, stop) in model.passage_ranges(&title, &parsed.body[cursor..end])? {
                chunks.push(Location { start: cursor + start, end: cursor + stop, page: location.page, section: location.section.clone() });
                paths.push(parsed.sections.get(index).map(serde_json::to_string).transpose()?);
            }
            cursor = end;
        }
    }
    if chunks.is_empty() { return Err(Error::Invalid("Document contains no indexable text".into())); }
    let transaction = db.connection.transaction()?;
    // Domain terms of the new title, project and tags; the legacy index applies them now,
    // the unified index rewrites affected rows in the background.
    if !crate::lexical::add_terms(&transaction, &crate::lexical::candidate_terms(&title, &options.project, &options.tags))?.is_empty() {
        crate::store::sync_experience_fts(&transaction)?;
    }
    transaction.execute("INSERT INTO kb_versions(id,source_id,kind,revision,title,project,tags,body,filename,media_type,sha256,original_path,locations,created_at_ms) VALUES(?1,?2,'document',?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13)",
        params![version, source, revision as i64, title, options.project, serde_json::to_string(&options.tags)?, parsed.body, filename, parsed.media_type, parsed.hash, path, serde_json::to_string(&parsed.locations)?, now_ms()])?;
    for (location, path) in chunks.iter().zip(&paths) {
        transaction.execute("INSERT INTO kb_chunks(version_id,text,location,section_path) VALUES(?1,?2,?3,?4)",
            params![version, &parsed.body[location.start..location.end], serde_json::to_string(location)?, path])?;
    }
    transaction.execute("UPDATE kb_versions SET chunk_count=?2,text_bytes=?3 WHERE id=?1", params![version,chunks.len() as i64,parsed.body.len() as i64])?;
    transaction.execute("UPDATE kb_jobs SET state='embedding',version_id=?2,total=?3,completed=0,updated_at_ms=?4 WHERE id=?1", params![job, version, chunks.len() as i64, now_ms()])?;
    transaction.commit()?;
    Ok(())
}

pub fn publish(db: &mut KnowledgeDb, job: &str, version: &str) -> Result<()> {
    let transaction = db.connection.transaction()?;
    let (source, revision): (String, u64) = transaction.query_row("SELECT source_id,revision FROM kb_versions WHERE id=?1", [version], |row| Ok((row.get(0)?,super::db::unsigned(row,1)?)))?;
    let current: Option<u64> = transaction.query_row("SELECT v.revision FROM kb_documents d JOIN kb_versions v ON d.version_id=v.id WHERE d.id=?1", [&source], |row| super::db::unsigned(row,0)).optional()?;
    if current.unwrap_or(0) + 1 != revision { return Err(Error::Conflict { expected: revision - 1, current: current.unwrap_or(0) }); }
    transaction.execute("UPDATE kb_versions SET state='obsolete' WHERE source_id=?1 AND kind='document' AND state='ready'", [&source])?;
    transaction.execute("UPDATE kb_versions SET state='ready' WHERE id=?1", [version])?;
    transaction.execute("INSERT INTO kb_documents(id,version_id,created_at_ms,updated_at_ms) VALUES(?1,?2,?3,?3) ON CONFLICT(id) DO UPDATE SET version_id=excluded.version_id,updated_at_ms=excluded.updated_at_ms", params![source, version, now_ms()])?;
    transaction.execute("UPDATE kb_jobs SET state='ready',completed=total,updated_at_ms=?2 WHERE id=?1", params![job, now_ms()])?;
    transaction.commit()?;
    Ok(())
}

/// A published document with the same file content, project, tags and (when one is given)
/// title. Tags are a set: their order, repetition and surrounding spaces do not make a new document.
pub fn duplicate_document(db: &KnowledgeDb, hash: &str, options: &ImportOptions) -> Result<Option<String>> {
    let tags = normalized_tags(&options.tags);
    let mut statement = db.connection.prepare("SELECT d.id,v.tags FROM kb_documents d JOIN kb_versions v ON v.id=d.version_id WHERE v.sha256=?1 AND v.project=?2 AND (?3='' OR v.title=?3) ORDER BY d.created_at_ms,d.id")?;
    let candidates = statement.query_map(params![hash, options.project, options.title], |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)))?;
    for candidate in candidates {
        let (id, stored) = candidate?;
        if normalized_tags(&serde_json::from_str::<Vec<String>>(&stored)?) == tags { return Ok(Some(id)); }
    }
    Ok(None)
}

/// Tags compared as a set: trimmed, sorted and without repeats.
pub fn normalized_tags(tags: &[String]) -> Vec<String> {
    let mut tags: Vec<String> = tags.iter().map(|tag| tag.trim().to_owned()).collect();
    tags.sort_unstable();
    tags.dedup();
    tags
}

fn extension(filename: &str) -> Result<String> {
    let extension = Path::new(filename).extension().map(|value| value.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    if !matches!(extension.as_str(), "md" | "markdown" | "txt" | "pdf") { return Err(Error::Invalid("Supported formats: .md, .markdown, .txt and text PDFs".into())); }
    Ok(extension)
}

fn markdown_locations(body: &str) -> Vec<Location> {
    let mut locations = Vec::new();
    let mut start = 0;
    let mut offset = 0;
    let mut section = None;
    let mut fenced = false;
    for line in body.split_inclusive('\n') {
        if line.trim_start().starts_with("```") || line.trim_start().starts_with("~~~") { fenced = !fenced; }
        let count = line.chars().take_while(|character| *character == '#').count();
        if !fenced && (1..=6).contains(&count) && line.as_bytes().get(count) == Some(&b' ') {
            if offset > start { locations.push(Location { page: None, section, start, end: offset }); }
            section = Some(line[count..].trim().to_owned()); start = offset;
        }
        offset += line.len();
    }
    if start < body.len() { locations.push(Location { page: None, section, start, end: body.len() }); }
    locations
}

/// Heading path of each Markdown location, outermost heading first. Every location after
/// the preamble starts at its heading line; a heading closes the open headings of the same
/// or a deeper level.
pub fn section_paths(body: &str, locations: &[Location]) -> Vec<Vec<String>> {
    let mut open: Vec<(usize, String)> = Vec::new();
    locations.iter().map(|location| {
        if let Some(section) = &location.section {
            let level = body.get(location.start..).unwrap_or_default().chars().take_while(|character| *character == '#').count();
            if (1..=6).contains(&level) {
                while open.last().is_some_and(|(open_level, _)| *open_level >= level) { open.pop(); }
                open.push((level, section.clone()));
            }
        }
        open.iter().map(|(_, heading)| heading.clone()).collect()
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn section_paths_follow_heading_levels() {
        let body = "intro\n# Guide\ntext\n## Install\nsteps\n### Linux\napt\n## Upgrade\nnotes\n# Appendix\nend\n";
        let locations = markdown_locations(body);
        let paths = section_paths(body, &locations);
        let expected: Vec<Vec<&str>> = vec![vec![], vec!["Guide"], vec!["Guide", "Install"], vec!["Guide", "Install", "Linux"], vec!["Guide", "Upgrade"], vec!["Appendix"]];
        assert_eq!(paths, expected.into_iter().map(|path| path.into_iter().map(String::from).collect::<Vec<_>>()).collect::<Vec<_>>());
        // A skipped level still nests under the nearest outer heading.
        let body = "## Deep\nx\n# Top\n### Child\ny\n";
        let paths = section_paths(body, &markdown_locations(body));
        assert_eq!(paths, vec![vec!["Deep".to_owned()], vec!["Top".to_owned()], vec!["Top".to_owned(), "Child".to_owned()]]);
    }
}
