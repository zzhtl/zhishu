//! zhishu builds tokenizers from vendor/tokenizers-0.23.2, whose Unigram trie is patched to
//! take less memory (vendor/README.md). Tokenization must stay exactly that of the unpatched
//! crate: tests/data/tokenizer-ids.json holds fixed texts with the token ids unpatched
//! tokenizers 0.23.2 produced for them. With ZHISHU_WRITE_TOKENIZER_IDS=1 the model test
//! writes the ids of the linked tokenizers into that file instead of comparing; only for
//! regenerating it with the `[patch.crates-io]` entry removed.
use serde_json::{Value, json};
use tokenizers::{Tokenizer, models::unigram::Unigram};

const IDS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/tokenizer-ids.json");

fn expected() -> Value { serde_json::from_slice(&std::fs::read(IDS).unwrap()).unwrap() }

/// The small vocabulary of the file: tokens sharing prefixes, multi-byte characters and
/// text that only the unknown token covers.
fn small_tokenizer(unigram: &Value) -> Tokenizer {
    let vocab = unigram["vocab"].as_array().unwrap().iter()
        .map(|entry| (entry[0].as_str().unwrap().to_owned(), entry[1].as_f64().unwrap())).collect();
    Tokenizer::new(Unigram::from(vocab, Some(unigram["unk_id"].as_u64().unwrap() as usize), false).unwrap())
}

/// The token ids of `text`, space-separated as the file keeps them.
fn ids(tokenizer: &Tokenizer, text: &str, special_tokens: bool) -> String {
    tokenizer.encode(text, special_tokens).unwrap().get_ids().iter().map(u32::to_string).collect::<Vec<_>>().join(" ")
}

#[test]
fn small_unigram_vocabulary_tokenizes_as_upstream() {
    let expected = expected();
    let tokenizer = small_tokenizer(&expected["unigram"]);
    let cases = expected["unigram"]["cases"].as_array().unwrap();
    assert!(cases.len() >= 10);
    for case in cases {
        let text = case["text"].as_str().unwrap();
        assert_eq!(ids(&tokenizer, text, false), case["ids"].as_str().unwrap(), "{text:?}");
    }
}

#[test]
#[ignore = "requires the pinned model at .local/validation/model; run after zhishu init"]
fn real_model_tokenizer_matches_upstream_token_ids() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(".local/validation/model/tokenizer.json");
    let tokenizer = Tokenizer::from_file(path).unwrap();
    let mut expected = expected();
    if std::env::var_os("ZHISHU_WRITE_TOKENIZER_IDS").is_some() {
        let small = small_tokenizer(&expected["unigram"]);
        for case in expected["unigram"]["cases"].as_array_mut().unwrap() { case["ids"] = json!(ids(&small, case["text"].as_str().unwrap(), false)); }
        for case in expected["xlmr"].as_array_mut().unwrap() { case["ids"] = json!(ids(&tokenizer, case["text"].as_str().unwrap(), true)); }
        std::fs::write(IDS, serde_json::to_string_pretty(&expected).unwrap() + "\n").unwrap();
        return;
    }
    let cases = expected["xlmr"].as_array().unwrap();
    assert!(cases.len() >= 20);
    for case in cases {
        let text = case["text"].as_str().unwrap();
        assert_eq!(ids(&tokenizer, text, true), case["ids"].as_str().unwrap(), "{text:?}");
    }
    // The long texts reach well past the model window.
    assert!(cases.iter().any(|case| case["ids"].as_str().unwrap().split(' ').count() > 1000));
}
