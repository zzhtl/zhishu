# vendor/

## tokenizers-0.23.2（打过补丁）

`tokenizers-0.23.2/` 是 crates.io 上 `tokenizers` 0.23.2 的源码，只改了一个文件。根目录 `Cargo.toml` 的 `[patch.crates-io]` 指向它，知书和 fastembed 都用这一份。

- 来源：<https://crates.io/crates/tokenizers/0.23.2>，即 Hugging Face tokenizers（<https://github.com/huggingface/tokenizers>）的 `tokenizers/` 目录，提交 `88a4498ad4ea1a9487b0a9b0ff881383fd5a06a3`（见 `.cargo_vcs_info.json`）。`.crate` 文件的 SHA-256 为 `7afbf6e88718afcc138bad01d6ccc3051dbbc3b2ce9793d8b8a3aeb610969cfc`，与打补丁前 `Cargo.lock` 中的 checksum 相同。
- 许可证：Apache-2.0，原文见 `tokenizers-0.23.2/LICENSE`。上游 crate 没有 NOTICE 文件。
- 与上游 crate 的差别：删去了 `benches/` 和 `tests/`（基准和测试，构建不用）；`src/models/unigram/trie.rs` 按 `tokenizers-0.23.2-flat-trie.patch` 修改。其余文件原样保留。

### 改了什么，为什么

向量模型 multilingual-e5-small 用 XLM-RoBERTa 的 Unigram tokenizer，词表 250 002 个词。Unigram 模型用一个字节 trie 找出文本中每个位置开头的所有词。上游的 trie 在每个节点里放一个 `AHashMap` 保存子节点；这个词表的 trie 因此占约 200 MB，tokenizer 合计常驻约 252 MB。

补丁把 trie 改成一个数组：节点按广度优先排列，每个节点 12 字节（标签、是否为词尾、第一个子节点的下标、子节点个数），同一节点的子节点相邻、按标签排序，查找子节点用二分。查找规则不变（按标签精确匹配子节点），所以分词结果不变。tokenizer 常驻内存从约 252 MB 降到约 51 MB，加载快约 0.1 秒，查询向量化耗时不变。`trie` 是 crate 内部模块，公开接口没有变化。

### 升级 fastembed 或 tokenizers 时重新打补丁

1. 升级后看 `Cargo.lock` 里 `tokenizers` 的版本要求。仍是 0.23.2 时不用改动。
2. 需要新版本 X.Y.Z 时：
   1. 暂时删去 `[patch.crates-io]` 中的 `tokenizers`，执行 `cargo update -p tokenizers` 和 `cargo fetch`，从 `~/.cargo/registry/src/*/tokenizers-X.Y.Z/` 复制到 `vendor/tokenizers-X.Y.Z/`，删去其中的 `benches/` 和 `tests/`。
   2. 比较新旧版本的 `src/models/unigram/trie.rs`。没有变化时执行 `patch -p1 -d vendor/tokenizers-X.Y.Z < vendor/tokenizers-0.23.2-flat-trie.patch`；有变化时按同样的思路改写，再用 `diff -u --label a/src/models/unigram/trie.rs --label b/src/models/unigram/trie.rs 上游文件 改后文件` 生成新的补丁文件。
   3. 把 `[patch.crates-io]` 指向新目录，删除旧目录和旧补丁，更新本说明。
   4. 上游以后若自己改成了紧凑的 trie，可以直接删除 vendor 目录和 `[patch.crates-io]`。
3. 验证，以下都要通过：
   - `cargo test --test tokenizer`：小词表用例，不需要模型。
   - `cargo test --test tokenizer -- --ignored`：用模型自带的 `tokenizer.json` 对固定样例分词（中文、英文、混合、长文本、特殊字符），token id 必须与 `tests/data/tokenizer-ids.json` 一致。这份预期值由未打补丁的 tokenizers 0.23.2 生成。升级 tokenizers 本身也可能改变分词：先在删去 `[patch.crates-io]` 的状态下设 `ZHISHU_WRITE_TOKENIZER_IDS=1` 运行这个测试，用未打补丁的新版本重写预期值，用 `git diff` 确认预期值没有变化（有变化说明上游改了分词，要另行评估对已存向量的影响），再恢复 `[patch.crates-io]`，不设该变量再跑一遍。
   - `cargo test --release --test embedding -- --ignored real_model_matches_fastembed_bit_for_bit`，可用 `ZHISHU_PARITY_TEXTS` 加入更多查询和段落。注意这个测试里作参照的 fastembed 也用打过补丁的 tokenizers，测试通过本身不能证明补丁正确；要把它打印的 sha256 与打补丁前（或升级前）的值比较。
   - 内存：服务空闲时的 `RssAnon` 应比不打补丁时低约 200 MB。
