use zhishu::{error::Error, model::*, store::Store};

fn directory() -> tempfile::TempDir {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/test-data");
    std::fs::create_dir_all(&root).unwrap();
    tempfile::tempdir_in(root).unwrap()
}

fn input(body: &str, score: Option<u8>) -> ExperienceInput {
    ExperienceInput { title:"知识条目".into(),body:body.into(),score,..Default::default() }
}

fn vector(similarity: f32) -> Vec<f32> {
    let mut vector = vec![0.0;DIMENSIONS];
    vector[0] = similarity;
    vector[1] = (1.0-similarity*similarity).sqrt();
    vector
}

fn chunks(input: &ExperienceInput, similarity: f32) -> Vec<EmbeddedChunk> {
    vec![EmbeddedChunk { start:0,end:input.body.len(),vector:vector(similarity) }]
}

fn query(text: &str, mode: SearchMode) -> SearchRequest {
    SearchRequest { query:text.into(),mode,limit:5,filter:Filter::default() }
}

#[test]
fn correction_and_deletion_replace_every_index_and_survive_reopen() {
    let dir = directory();
    let path = dir.path().join("db.sqlite3");
    let mut store = Store::open(&path).unwrap();
    let id = uuid::Uuid::now_v7().to_string();
    let old = input("原先错误 err_original_71",Some(99));
    let first = store.put(&id,&old,None,&chunks(&old,0.99),"fixture").unwrap();
    assert_eq!(store.keyword_search(&query("err_original_71",SearchMode::Keyword)).unwrap().len(),1);
    let corrected = input("纠正后的事实 err_corrected_83",None);
    let second = store.put(&id,&corrected,Some(1),&chunks(&corrected,0.90),"fixture").unwrap();
    assert_eq!(second.created_at_ms,first.created_at_ms);
    assert_eq!(second.revision,2);
    assert_eq!(second.content.score,None);
    assert!(store.keyword_search(&query("err_original_71",SearchMode::Keyword)).unwrap().is_empty());
    assert_eq!(store.keyword_search(&query("err_corrected_83",SearchMode::Keyword)).unwrap().len(),1);
    assert!(store.semantic_search(&query("old",SearchMode::Semantic),&vector(1.0),0.95).unwrap().is_empty());
    assert_eq!(store.chunk_count().unwrap(),1);
    drop(store);
    let mut store = Store::open(&path).unwrap();
    assert_eq!(store.get(&id).unwrap().content.body,corrected.body);
    store.delete(&id,2).unwrap();
    drop(store);
    let store = Store::open(&path).unwrap();
    assert_eq!(store.count().unwrap(),0);
    assert_eq!(store.chunk_count().unwrap(),0);
    assert!(store.keyword_search(&query("err_corrected_83",SearchMode::Keyword)).unwrap().is_empty());
    assert!(store.semantic_search(&query("corrected",SearchMode::Semantic),&vector(1.0),0.8).unwrap().is_empty());
}

#[test]
fn relevance_gate_precedes_rating_and_filters_apply_before_limit() {
    let dir = directory();
    let mut store = Store::open(&dir.path().join("db")).unwrap();
    let mut ids = Vec::new();
    for (similarity,score,project) in [(0.0,Some(100),"target"),(0.95,None,"target"),(0.95,Some(80),"target"),(1.0,Some(100),"other")] {
        let id = uuid::Uuid::now_v7().to_string();
        let mut value = input("共同内容",score);
        value.project = project.into();
        value.tags = vec!["rust".into()];
        store.put(&id,&value,None,&chunks(&value,similarity),"fixture").unwrap();
        ids.push(id);
    }
    let mut request = query("相关内容",SearchMode::Semantic);
    request.limit = 2;
    request.filter = Filter { project:Some("target".into()),tags:vec!["rust".into()] };
    let hits = store.semantic_search(&request,&vector(1.0),0.8).unwrap();
    assert_eq!(hits.iter().map(|h| &h.experience.id).collect::<Vec<_>>(),vec![&ids[2],&ids[1]]);
    request.filter.tags = vec!["missing".into()];
    assert!(store.semantic_search(&request,&vector(1.0),0.8).unwrap().is_empty());
}

#[test]
fn entire_relevance_band_is_sorted_before_limit_and_chunks_are_deduplicated() {
    let dir = directory();
    let mut store = Store::open(&dir.path().join("db")).unwrap();
    for _ in 0..65 {
        let value = input("same",Some(1));
        store.put(&uuid::Uuid::now_v7().to_string(),&value,None,&chunks(&value,0.955),"fixture").unwrap();
    }
    let id = uuid::Uuid::now_v7().to_string();
    let value = input("many chunks",Some(100));
    let many: Vec<_> = (0..70).map(|_| EmbeddedChunk { start:0,end:value.body.len(),vector:vector(0.945) }).collect();
    store.put(&id,&value,None,&many,"fixture").unwrap();
    let mut request = query("same",SearchMode::Semantic);
    request.limit = 2;
    let hits = store.semantic_search(&request,&vector(1.0),0.8).unwrap();
    assert_eq!(hits.len(),2);
    assert_eq!(hits[0].experience.id,id);
    assert_ne!(hits[0].experience.id,hits[1].experience.id);
}

#[test]
fn conflicts_and_failed_index_updates_preserve_original_data() {
    let dir = directory();
    let path = dir.path().join("db");
    let mut store = Store::open(&path).unwrap();
    let id = uuid::Uuid::now_v7().to_string();
    let original = input("oldtoken",Some(20));
    store.put(&id,&original,None,&chunks(&original,0.99),"fixture").unwrap();
    store.rate(&id,1,Some(60),"verified in test").unwrap();
    assert!(matches!(store.delete(&id,1),Err(Error::Conflict { current:2,.. })));
    assert!(matches!(store.rate(&id,1,None,""),Err(Error::Conflict { current:2,.. })));
    let external = rusqlite::Connection::open(&path).unwrap();
    external.execute_batch("CREATE TRIGGER fail_chunk BEFORE INSERT ON chunks BEGIN SELECT RAISE(ABORT,'injected storage failure'); END;").unwrap();
    let replacement = input("newtoken",None);
    assert!(store.put(&id,&replacement,Some(2),&chunks(&replacement,0.9),"fixture").is_err());
    assert_eq!(store.get(&id).unwrap().content.body,"oldtoken");
    assert_eq!(store.get(&id).unwrap().revision,2);
    assert_eq!(store.keyword_search(&query("oldtoken",SearchMode::Keyword)).unwrap().len(),1);
    assert!(store.keyword_search(&query("newtoken",SearchMode::Keyword)).unwrap().is_empty());
    assert_eq!(store.semantic_search(&query("old",SearchMode::Semantic),&vector(1.0),0.98).unwrap().len(),1);
}

#[test]
fn unscored_entries_use_insertion_time_and_ratings_do_not_reinsert() {
    let dir = directory();
    let path = dir.path().join("db");
    let mut store = Store::open(&path).unwrap();
    let ids: Vec<_> = (0..3).map(|_| uuid::Uuid::now_v7().to_string()).collect();
    for (i,id) in ids.iter().enumerate() {
        let value = input("same",None);
        store.put(id,&value,None,&chunks(&value,0.95),"fixture").unwrap();
        rusqlite::Connection::open(&path).unwrap().execute("UPDATE experiences SET created_at_ms=?2 WHERE id=?1",rusqlite::params![id,(i+1) as i64]).unwrap();
    }
    store.rate(&ids[0],1,None,"仍未评分").unwrap();
    let hits = store.semantic_search(&query("same",SearchMode::Semantic),&vector(1.0),0.8).unwrap();
    assert_eq!(hits.iter().map(|h| &h.experience.id).collect::<Vec<_>>(),ids.iter().rev().collect::<Vec<_>>());
}

#[test]
fn literal_queries_chinese_keywords_and_invalid_inputs() {
    let dir = directory();
    let mut store = Store::open(&dir.path().join("db")).unwrap();
    let value = input("数据库连接超时，检查连接池配置。ERR_CONN_42",None);
    store.put(&uuid::Uuid::now_v7().to_string(),&value,None,&chunks(&value,0.95),"fixture").unwrap();
    assert_eq!(store.keyword_search(&query("连接池",SearchMode::Keyword)).unwrap().len(),1);
    assert_eq!(store.keyword_search(&query("ERR_CONN_42",SearchMode::Keyword)).unwrap().len(),1);
    assert!(store.keyword_search(&query("\" OR nonexistent OR \"",SearchMode::Keyword)).unwrap().is_empty());
    assert!(store.keyword_search(&query("火星飞船",SearchMode::Keyword)).unwrap().is_empty());
    assert!(store.check_model("other-model").is_err());
    assert!(store.semantic_search(&query("q",SearchMode::Semantic),&[f32::NAN;DIMENSIONS],0.8).is_err());
    assert!(store.semantic_search(&query("q",SearchMode::Semantic),&[0.0;DIMENSIONS],0.8).is_err());
    assert!(serde_json::from_str::<ExperienceInput>(r#"{"title":"a","body":"b","scroe":99}"#).is_err());
    assert!(input("body",Some(101)).validate().is_err());
}

#[test]
fn initial_vec0_format_migrates_without_losing_vectors_or_metadata() {
    let dir=directory();
    let path=dir.path().join("db");
    let id=uuid::Uuid::now_v7().to_string();
    let mut store=Store::open(&path).unwrap();
    let value=input("migration-token",Some(81));
    store.put(&id,&value,None,&chunks(&value,0.95),"fixture").unwrap();
    drop(store);
    let connection=rusqlite::Connection::open(&path).unwrap();
    connection.execute_batch("BEGIN;
        ALTER TABLE vec_chunks RENAME TO saved_vectors;
        CREATE VIRTUAL TABLE vec_chunks USING vec0(embedding float[384] distance_metric=cosine);
        INSERT INTO vec_chunks(rowid,embedding) SELECT rowid,embedding FROM saved_vectors;
        DROP TABLE saved_vectors;
        PRAGMA user_version=1;
        COMMIT;").unwrap();
    drop(connection);
    let store=Store::open(&path).unwrap();
    let entry=store.get(&id).unwrap();
    assert_eq!(entry.content.score,Some(81));
    assert_eq!(entry.revision,1);
    assert_eq!(store.semantic_search(&query("migration",SearchMode::Semantic),&vector(1.0),0.9).unwrap()[0].experience.id,id);
    assert_eq!(store.keyword_search(&query("migration-token",SearchMode::Keyword)).unwrap().len(),1);
}

#[test]
fn exact_keywords_survive_semantic_threshold_and_rank_by_relevance_before_rating() {
    let dir = directory();
    let mut store = Store::open(&dir.path().join("db")).unwrap();
    let mut ids = Vec::new();
    for (body,score,similarity) in [("ERR_CONN_42",Some(10),0.99),("排查步骤 ERR_CONN_42：检查配置并重新连接。",Some(95),0.2),("ERR_CONN_43",Some(100),0.99)] {
        let value = input(body,score);
        let id = uuid::Uuid::now_v7().to_string();
        store.put(&id,&value,None,&chunks(&value,similarity),"fixture").unwrap();
        ids.push(id);
    }
    for mode in [SearchMode::Keyword,SearchMode::Hybrid] {
        let request = query("ERR_CONN_42",mode);
        let hits = match mode {
            SearchMode::Keyword => store.keyword_search(&request).unwrap(),
            SearchMode::Hybrid => store.ranked_search(&request,&vector(1.0),0.88).unwrap(),
            SearchMode::Semantic => unreachable!(),
        };
        // The low-similarity exact match survives the threshold. The more relevant entry ranks
        // first even though its rating is lower: ratings only order one relevance band.
        assert_eq!(hits.iter().map(|h| &h.experience.id).collect::<Vec<_>>(),vec![&ids[0],&ids[1]],"mode {mode:?}");
    }
}

#[test]
fn technical_identifiers_match_as_phrases_and_excerpt_contains_the_match() {
    let dir = directory();
    let mut store = Store::open(&dir.path().join("db")).unwrap();
    let target = input(&format!("{}\nERR_CONN_42 表示连接错误。","前面的背景说明。".repeat(100)),None);
    let id = uuid::Uuid::now_v7().to_string();
    store.put(&id,&target,None,&chunks(&target,0.2),"fixture").unwrap();
    let noise = input("ERR status CONN timeout 42",Some(100));
    store.put(&uuid::Uuid::now_v7().to_string(),&noise,None,&chunks(&noise,0.1),"fixture").unwrap();
    let hits = store.keyword_search(&query("ERR_CONN_42",SearchMode::Keyword)).unwrap();
    assert_eq!(hits.len(),1);
    assert_eq!(hits[0].experience.id,id);
    assert!(hits[0].excerpt.contains("ERR_CONN_42"));
    assert_eq!(target.body.get(hits[0].excerpt_start..hits[0].excerpt_end),Some(hits[0].excerpt.as_str()));
}

#[test]
fn ranked_search_keeps_all_exact_matches_before_limit_and_respects_filters() {
    let dir = directory();
    let mut store = Store::open(&dir.path().join("db")).unwrap();
    let mut ids = Vec::new();
    for (body,score,project,tags) in [("数据库连接池耗尽",Some(10),"target",vec!["db".into()]),("连接池需要及时归还连接以免耗尽",Some(99),"target",vec!["db".into()]),("连接池耗尽",Some(100),"other",vec!["db".into()]),("连接池耗尽",Some(100),"target",vec!["other".into()])] {
        let mut value = input(body,score);
        value.project = project.into(); value.tags = tags;
        let id = uuid::Uuid::now_v7().to_string();
        store.put(&id,&value,None,&chunks(&value,0.2),"fixture").unwrap();
        ids.push(id);
    }
    let mut request = query("连接池 耗尽",SearchMode::Hybrid);
    request.filter = Filter { project:Some("target".into()),tags:vec!["db".into()] };
    let hits = store.ranked_search(&request,&vector(1.0),0.88).unwrap();
    assert_eq!(hits.iter().map(|h| &h.experience.id).collect::<Vec<_>>(),vec![&ids[1],&ids[0]]);
    request.limit = 1;
    assert_eq!(store.ranked_search(&request,&vector(1.0),0.88).unwrap()[0].experience.id,ids[1]);
}

#[test]
fn warm_search_index_observes_local_and_external_commits() {
    let dir = directory();
    let path = dir.path().join("db");
    let mut store = Store::open(&path).unwrap();
    let first = uuid::Uuid::now_v7().to_string();
    let second = uuid::Uuid::now_v7().to_string();
    let value = input("cachedtoken",Some(20));
    store.put(&first,&value,None,&chunks(&value,0.95),"fixture").unwrap();
    let request = query("cachedtoken",SearchMode::Hybrid);
    let search = |store:&Store| store.ranked_search(&request,&vector(1.0),0.8).unwrap();
    assert_eq!(search(&store)[0].experience.id,first);
    store.put(&second,&value,None,&chunks(&value,0.94),"fixture").unwrap();
    store.rate(&second,1,Some(90),"updated rating").unwrap();
    assert_eq!(search(&store)[0].experience.id,second);
    store.rate(&second,2,Some(99),"rating with a warm index").unwrap();
    assert_eq!(search(&store)[0].experience.content.score,Some(99));
    let mut writer = Store::open(&path).unwrap();
    writer.rate(&first,1,Some(100),"external rating").unwrap();
    assert_eq!(search(&store)[0].experience.id,first);
    let mut corrected = input("replacementtoken",None);
    corrected.project = "changed".into();
    corrected.tags = vec!["new".into()];
    writer.put(&first,&corrected,Some(2),&chunks(&corrected,0.1),"fixture").unwrap();
    assert_eq!(search(&store).len(),1);
    assert_eq!(search(&store)[0].experience.id,second);
    let mut filtered = query("replacementtoken",SearchMode::Hybrid);
    filtered.filter = Filter { project:Some("changed".into()),tags:vec!["new".into()] };
    assert_eq!(store.ranked_search(&filtered,&vector(1.0),0.8).unwrap()[0].experience.id,first);
    writer.delete(&second,3).unwrap();
    assert!(search(&store).is_empty());
    store.delete(&first,3).unwrap();
    assert!(store.ranked_search(&filtered,&vector(1.0),0.8).unwrap().is_empty());
}

#[test]
fn cached_cosine_matches_sqlite_for_unnormalized_vectors_and_best_chunks() {
    let dir = directory();
    let path = dir.path().join("db");
    let mut store = Store::open(&path).unwrap();
    let mut state = 71_u64;
    let mut random_vector = || (0..DIMENSIONS).map(|_| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((state>>32) as u32 as f32/u32::MAX as f32-0.5)*10.0
    }).collect::<Vec<_>>();
    for _ in 0..40 {
        let value = input("第一段。第二段。",None);
        let chunks = vec![EmbeddedChunk { start:0,end:12,vector:random_vector() },EmbeddedChunk { start:12,end:24,vector:random_vector() }];
        store.put(&uuid::Uuid::now_v7().to_string(),&value,None,&chunks,"fixture").unwrap();
    }
    let connection = rusqlite::Connection::open(&path).unwrap();
    for _ in 0..4 {
        let vector = random_vector();
        let bytes = zhishu::store::vector_bytes(&vector);
        let mut request = query("cosine reference",SearchMode::Semantic);
        request.limit = 100;
        let hits = store.semantic_search(&request,&vector,-1.0).unwrap();
        assert_eq!(hits.len(),40);
        for hit in hits {
            let (similarity,start):(f64,i64) = connection.query_row("SELECT 1.0-vec_distance_cosine(v.embedding,?1),c.start_byte FROM chunks c JOIN vec_chunks v ON v.rowid=c.id WHERE c.entry_id=?2 ORDER BY vec_distance_cosine(v.embedding,?1),c.id LIMIT 1",rusqlite::params![bytes,hit.experience.id],|r| Ok((r.get(0)?,r.get(1)?))).unwrap();
            assert!((hit.semantic_similarity.unwrap()-similarity).abs()<0.000001);
            assert_eq!(hit.excerpt_start,start as usize);
        }
    }
}

#[test]
fn unknown_identifiers_cannot_be_replaced_by_semantically_similar_documents() {
    let dir = directory();
    let mut store = Store::open(&dir.path().join("db")).unwrap();
    let value = input("ERR_CONN_42 表示连接错误",Some(100));
    let id = uuid::Uuid::now_v7().to_string();
    store.put(&id,&value,None,&chunks(&value,1.0),"fixture").unwrap();
    for text in ["ERR_CONN_43","如何修复 unknown_error_73","foo::unknown"] {
        assert!(store.ranked_search(&query(text,SearchMode::Hybrid),&vector(1.0),0.8).unwrap().is_empty());
    }
    assert_eq!(store.ranked_search(&query("怎样修复 ERR_CONN_42",SearchMode::Hybrid),&vector(0.0),0.8).unwrap()[0].experience.id,id);
}

#[test]
fn hybrid_and_legacy_name_recall_both_literal_and_semantic_routes() {
    let dir = directory();
    let mut store = Store::open(&dir.path().join("db")).unwrap();
    let value = input("连接池耗尽",None);
    let id = uuid::Uuid::now_v7().to_string();
    store.put(&id,&value,None,&chunks(&value,0.2),"fixture").unwrap();
    let request = query("连接池耗尽",SearchMode::Hybrid);
    let hits = store.ranked_search(&request,&vector(1.0),0.88).unwrap();
    assert_eq!(hits[0].experience.id,id);
    assert!(matches!(hits[0].mode,SearchMode::Hybrid));
    let legacy = store.ranked_search(&query("连接池耗尽",SearchMode::Semantic),&vector(1.0),0.88).unwrap();
    assert_eq!(legacy[0].experience.id,id);
    assert!(matches!(legacy[0].mode,SearchMode::Semantic));
    let paraphrase = query("请求在排队等待可用资源",SearchMode::Hybrid);
    assert!(store.keyword_search(&paraphrase).unwrap().is_empty());
    assert_eq!(store.ranked_search(&paraphrase,&vector(0.2),0.88).unwrap()[0].experience.id,id);
}
