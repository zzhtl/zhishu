BEGIN IMMEDIATE;
CREATE TABLE kb_documents(id TEXT PRIMARY KEY,version_id TEXT NOT NULL,created_at_ms INTEGER NOT NULL,updated_at_ms INTEGER NOT NULL);
CREATE TABLE kb_versions(
 id TEXT PRIMARY KEY,source_id TEXT NOT NULL,kind TEXT NOT NULL,revision INTEGER NOT NULL CHECK(revision>0),
 title TEXT NOT NULL,project TEXT NOT NULL,tags TEXT NOT NULL,body TEXT NOT NULL,
 filename TEXT NOT NULL DEFAULT '',media_type TEXT NOT NULL DEFAULT '',sha256 TEXT NOT NULL DEFAULT '',
 original_path TEXT NOT NULL DEFAULT '',locations TEXT NOT NULL DEFAULT '[]',state TEXT NOT NULL DEFAULT 'staging',
 created_at_ms INTEGER NOT NULL,chunk_count INTEGER NOT NULL DEFAULT 0,text_bytes INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX kb_versions_source ON kb_versions(source_id,kind,state);
CREATE TABLE kb_chunks(
 id INTEGER PRIMARY KEY AUTOINCREMENT,version_id TEXT NOT NULL REFERENCES kb_versions(id) ON DELETE CASCADE,
 text TEXT NOT NULL,location TEXT NOT NULL,vector BLOB,indexed INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX kb_chunks_version ON kb_chunks(version_id,indexed,id);
CREATE INDEX kb_chunks_indexed ON kb_chunks(indexed);
CREATE TABLE kb_stats(id INTEGER PRIMARY KEY CHECK(id=1),documents INTEGER NOT NULL,chunks INTEGER NOT NULL);
INSERT INTO kb_stats VALUES(1,0,0);
CREATE TRIGGER kb_document_count_insert AFTER INSERT ON kb_documents BEGIN UPDATE kb_stats SET documents=documents+1 WHERE id=1; END;
CREATE TRIGGER kb_document_count_delete AFTER DELETE ON kb_documents BEGIN UPDATE kb_stats SET documents=documents-1 WHERE id=1; END;
CREATE TRIGGER kb_version_publish AFTER UPDATE OF state ON kb_versions WHEN OLD.state!='ready' AND NEW.state='ready' BEGIN UPDATE kb_stats SET chunks=chunks+NEW.chunk_count WHERE id=1; END;
CREATE TRIGGER kb_version_retire AFTER UPDATE OF state ON kb_versions WHEN OLD.state='ready' AND NEW.state!='ready' BEGIN UPDATE kb_stats SET chunks=chunks-OLD.chunk_count WHERE id=1; END;
CREATE TRIGGER kb_version_delete AFTER DELETE ON kb_versions WHEN OLD.state='ready' BEGIN UPDATE kb_stats SET chunks=chunks-OLD.chunk_count WHERE id=1; END;
CREATE VIRTUAL TABLE kb_fts USING fts5(title,body,tokenize='unicode61');
CREATE TABLE kb_jobs(
 id TEXT PRIMARY KEY,source_id TEXT NOT NULL,filename TEXT NOT NULL,path TEXT NOT NULL,options TEXT NOT NULL,
 state TEXT NOT NULL,completed INTEGER NOT NULL DEFAULT 0,total INTEGER NOT NULL DEFAULT 0,version_id TEXT,
 error TEXT,created_at_ms INTEGER NOT NULL,updated_at_ms INTEGER NOT NULL
);
CREATE INDEX kb_jobs_state ON kb_jobs(state,created_at_ms);
CREATE TABLE kb_changes(source_id TEXT PRIMARY KEY,revision INTEGER NOT NULL);
INSERT INTO kb_changes SELECT id,revision FROM experiences;
CREATE TRIGGER kb_experience_insert AFTER INSERT ON experiences BEGIN
 INSERT INTO kb_changes VALUES(NEW.id,NEW.revision) ON CONFLICT(source_id) DO UPDATE SET revision=excluded.revision;
END;
CREATE TRIGGER kb_experience_update AFTER UPDATE ON experiences BEGIN
 INSERT INTO kb_changes VALUES(NEW.id,NEW.revision) ON CONFLICT(source_id) DO UPDATE SET revision=excluded.revision;
END;
CREATE TRIGGER kb_experience_delete AFTER DELETE ON experiences BEGIN
 INSERT INTO kb_changes VALUES(OLD.id,0) ON CONFLICT(source_id) DO UPDATE SET revision=0;
END;
CREATE TABLE kb_conversations(id TEXT PRIMARY KEY,title TEXT NOT NULL,created_at_ms INTEGER NOT NULL,updated_at_ms INTEGER NOT NULL);
CREATE TABLE kb_messages(
 seq INTEGER PRIMARY KEY,id TEXT NOT NULL UNIQUE,conversation_id TEXT NOT NULL REFERENCES kb_conversations(id) ON DELETE CASCADE,
 role TEXT NOT NULL,body TEXT NOT NULL,state TEXT NOT NULL,citations TEXT NOT NULL,error TEXT,created_at_ms INTEGER NOT NULL
);
CREATE INDEX kb_messages_conversation ON kb_messages(conversation_id,seq);
PRAGMA user_version=3;
COMMIT;
