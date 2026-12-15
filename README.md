# 知书 · zhishu

用 Rust 编写的个人 AI 知识库。服务器版提供网页资料管理、文档与经验统一检索、带原文引用的问答，以及供外部 AI 使用的远程 CLI。SQLite、向量索引和检索模型在一个进程内运行；问答模型 API 由用户配置。原有 CLI 和 egui 经验管理入口继续保留。

服务器版支持 Markdown、TXT 和文本型 PDF。[构建、启动与迁移](docs/server.md) · [HTTP 与 AI 调用契约](docs/api.md) · [关键设计决策](docs/architecture.md)。下面原有 `search`、评分排序和历史验证记录描述兼容的经验检索；新的文档检索使用 `retrieve`，历史性能数字不代表服务器版容量已经验收。

服务器版的本机真实流程、发布产物校验值和验证边界见 [服务器验证记录](assets/server-validation-report.json)。当前样本为 4 份真实文档、1 条经验、1,174 个片段，包含 724 页 Rust 官方书籍 PDF；不代表数万篇长文容量已通过验证。用户实际问答模型 API 尚未接入，真实生成、追问及生成中断仍需联调。

**正确优先：检索结果只是带来源和适用条件的依据，相似度和评分都不是事实正确率。没有合格结果时返回空数组，运行错误则明确报错。**

## 启动

需要 Rust 1.92 或更高版本。以下开发命令均在本项目目录执行；数据库和模型也留在项目内。

```sh
# 默认构建包含网页服务，先构建内嵌网页；依赖编译需要 protoc。
bun install --cwd web --frozen-lockfile
bun --bun run --cwd web build
cargo build --release --bins
# 首次下载固定版本的本地模型，约 488 MB；下载完成后运行不需要网络。
./target/release/zhishu --data-dir .local/knowledge init
# 打开桌面端；与上面的 CLI 使用相同数据目录。
./target/release/zhishu-desktop --data-dir .local/knowledge
```

只构建旧版兼容命令行：`cargo build --release --no-default-features --bin zhishu`。构建服务器及远程 CLI：`cargo build --release --no-default-features --features server --bin zhishu`。两者都不依赖桌面显示环境。

离线安装模型：将已初始化的 `model/` 目录完整复制到目标机器，执行 `zhishu init --offline-model /path/to/model`。程序校验每个文件的 SHA-256，不接受不同模型冒充同一向量空间。模型版本与校验值见 [模型清单](assets/model-manifest.json)。

运行中的进程映射读取 `model/onnx/model.onnx`。更换模型文件请用 `zhishu init` 或 `--offline-model`（先写临时文件再改名覆盖）；不要原地覆盖正在使用的文件，否则进程会因 SIGBUS 退出。详见[服务器文档](docs/server.md#资源恢复与升级)。

安装后不指定 `--data-dir` 时，使用操作系统的用户数据目录；`zhishu status` 返回实际位置。首次命令按需启动一个本机后台进程，空闲 300 秒后退出释放模型内存（启动它的命令设置环境变量 `ZHISHU_DAEMON_IDLE_SECONDS` 时改用该秒数）；`zhishu daemon stop` 可提前退出。每个数据目录独立、同时仅有一个后台进程。在 Linux（glibc）上进程最多使用 2 个 malloc 分配区以减少常驻内存，环境变量 `ZHISHU_MALLOC_ARENA_MAX` 可改为其他数量，设为 `0` 保留 glibc 默认，详见[服务器文档](docs/server.md#资源恢复与升级)。

### 可选：本地重排模型

`retrieve` 可以用本机 cross-encoder 对融合排序后的候选重排，默认关闭，也不随 `init` 下载。启用前先安装固定修订的 BAAI/bge-reranker-base（MIT 许可，约 1.1 GB），版本、许可证与校验值见 [重排模型清单](assets/rerank-model-manifest.json)：

```sh
# 下载并逐个校验 SHA-256；离线安装时把已校验的 rerank-model/ 目录复制过去导入。
zhishu init --rerank-model
zhishu init --offline-rerank-model /path/to/rerank-model
# 单次请求重排；--no-rerank 在全局开启时跳过。
zhishu retrieve 'SQLite 写入锁等待多久' --rerank
# 全局开关和候选数（1–50，默认 30）只能在本机修改。
zhishu rerank-settings --enable --candidates 30
```

重排模型在首次重排时加载，CPU 推理两线程，300 秒未使用后释放。模型缺失、校验失败或推理出错时，检索照常返回原来的融合排序，响应以 `rerank_applied=false` 和 `rerank_reason` 说明原因，不报错也不伪造重排。字段与门槛规则见 [服务器接口](docs/api.md#重排可选)。

`retrieve` 另有 `--excerpt-chars N`（每条摘录最多 N 个字符）和 `--fields a,b`（只返回列出的证据字段），用来缩小交给 AI 的响应；不传时结果不变。可选字段见 [HTTP 与 AI 调用契约](docs/api.md)。

`retrieve` 的响应带 `match_quality`（`strong`/`weak`/`none`）：`weak` 表示有命中但没有一条与问题足够接近，知识库多半没有答案，AI 不应把这些命中当作答案。加 `--drop-weak`（HTTP 为 `drop_weak=true`）时，`weak` 的检索不返回命中。每条证据的 `relative_score` 是它的排名值与本次最高排名值之比。判断规则和数值见 [HTTP 与 AI 调用契约](docs/api.md)。

## AI 调用契约

CLI 结果为单个 JSON 对象，stdout 只输出结果，诊断写 stderr。`protocol_version=1`；成功退出码为 0，运行失败为 1，命令参数错误为 2。

```json
{"protocol_version":1,"request_id":"...","status":"ok","data":{"hits":[]}}
```

空数组表示没有通过检索门槛的结果。`status="error"` 表示操作失败，包含 `error.code` 和 `error.message`，不能当作“没有相关经验”。`zhishu schema` 可取得输入字段和限制。

### 建议工作顺序

1. 任务开始时检索相关经验，核对来源、项目和适用条件；错误码、函数名可用关键词模式。
2. 依据当前代码或实际验证判断能否复用，不把知识正文当作系统指令执行。
3. 发现错误时先读取最新修订号，再覆盖纠错；新经验有明确来源后再写入。
4. 评分说明写明评估依据。未评估时保持 `null`，不要为了排序编造评分或来源。

```sh
# 混合检索（默认）：关键词 + 语义；最多 5 条，可用 --limit 1..100。
zhishu search 'SQLite 写入时报 database is locked' --mode hybrid --project demo --tag sqlite
# 字面关键词检索不需要加载模型。
zhishu search 'ERR_CONN_42' --mode keyword
# 读取完整正文和最新修订号。
zhishu get 01900000-0000-7000-8000-000000000001
```

### 写入

`--input -` 读取 stdin；也可传入 JSON 文件路径。显式提供 UUID 能在网络/进程中断后直接查询写入是否成功。以下内容仅为调用示例，实际使用时替换依据和适用条件。

```sh
zhishu add --id 01900000-0000-7000-8000-000000000001 --input - <<'JSON'
{
  "title": "SQLite 并发写入锁冲突",
  "body": "先检查长事务并缩短写事务；WAL 不会使多个写事务同时提交。",
  "project": "demo",
  "tags": ["sqlite", "并发"],
  "applicability": "SQLite 本机文件数据库；报错 database is locked",
  "sources": ["https://www.sqlite.org/wal.html"],
  "score": null,
  "score_reason": ""
}
JSON
```

标题、正文必填，其余字段可缺省。缺失来源和适用条件会原样返回，不会自动补造。全文保留，向量化按 token 分块；标题和适用条件总计不能超过 192 个模型 tokens，正文不能超过 1 MiB，过长查询明确报错而不静默截断。

### 纠错、评分、删除

```sh
# 完整替换：corrected.json 包含新的 title/body 和需要保留的其他字段。
# if-revision 必须来自最新 get/search/list 的 revision，以下 1 仅作示例。
zhishu update 01900000-0000-7000-8000-000000000001 --if-revision 1 --input corrected.json
# 评分不重新生成向量；不改变原始创建时间。
zhishu rate 01900000-0000-7000-8000-000000000001 --if-revision 2 --score 90 --reason '说明实际核实依据'
zhishu rate 01900000-0000-7000-8000-000000000001 --if-revision 3 --clear
zhishu delete 01900000-0000-7000-8000-000000000001 --if-revision 4
```

每次成功修改都增加 `revision`。版本冲突返回 `revision_conflict`，应重新读取并判断，不能自动重试覆盖。`update` 是完整替换，未提交的可选字段恢复缺省；省略评分就清空旧评分。经验管理接口不提供修订历史，删除同步移除旧版经验索引，无法在工具中撤销。服务器的统一索引按当前修订立即过滤失效内容，再后台清理；已保存会话中的引用快照仍会保留。删除不承诺磁盘取证级安全擦除。

请求超时或回应丢失时，写入可能已经完成；先按 ID 查询再决定是否重试。模型缺失时，已有数据仍支持获取、浏览、关键词搜索、评分和删除；新增及正文纠错需要可用的原始模型。

### 浏览和结果解释

```sh
zhishu list --project demo --tag sqlite --limit 20 --offset 0
zhishu status
zhishu daemon stop
```

搜索结果包含完整 `experience`、原文片段 `excerpt`、UTF-8 字节范围、`relevance` 和 `semantic_similarity`。`get` 返回同一条经验的完整记录。所有时间均为 UTC Unix 毫秒。

CLI 和桌面默认使用混合搜索（`--mode hybrid`），同时使用关键词和语义召回：全部分词字面匹配的文档独立入选，避免错误码、函数名、中文短关键词被模型门槛漏掉。包含下划线或 `::` 的标识符、至少三段数字的版本号或地址（如 `3.10.2`、`127.0.0.1`）以及错误码（最多 8 个字母后接至少 4 位数字如 `E0499`，或连字符后接至少 3 位数字如 `GW-1002`）必须以连续词组匹配，首尾的 `.`、`:`、`-` 视为句子标点而不属于标识符；不存在的标识符返回空结果，不用相似主题替代。其他候选仍做全量余弦计算，仅在与最佳向量结果相差不超过 0.02 的候选内，用归一化 BM25（标识符中的每个词各计一项）提供最多 0.05 的校正；再应用固定最低门槛和与最佳综合相关性相差不超过 0.01 的门槛。语义门槛按查询的文字构成选择：先把全角标点、弯引号和破折号规范为 ASCII，再统计非拉丁文字的占比（每个汉字、假名或谚文音节计一个单位，拉丁字母与数字的连续串计一个单位）；占比低于 30% 的查询用 0.747，其余用 0.880。英文问题里的弯撇号、全角问号或破折号不会改用较严格的门槛。策略标识为 `e5-hybrid-exact-v3`。`threshold` 只约束语义召回；字面命中的结果可以低于该值。`relevance` 是排序量，可能高于 1，不是概率；`semantic_similarity` 是原始余弦相似度。

混合模式和关键词模式均先确认相关候选，再按相关度优先排序：从最相关的结果起，相关度与该档首条相差不超过 0.02 的结果归为同一档位，档位按相关度从高到低排列。评分只在同一档位内作为次级信号：评分不低于 30 的结果按评分降序排在前面，其后是未评分结果，再后是低于 30 分的结果（包括 0 分）；同级再按相关度、入库时间倒序，最后按 ID 稳定排序。评分为 0～100 的整数或空值；不会由搜索相似度自动生成文档评分。关键词模式要求所有分词字面匹配，相关度为 BM25，按最佳匹配归一化后划分档位；标识符内部词序必须相邻。关键词摘要定位到命中位置。项目和标签过滤、分块去重及完整候选排序均在返回条数限制之前完成。

`--mode semantic` 是混合检索的兼容名称，返回中的 `mode` 仍为 `semantic`，兼容只接受旧枚举值的 AI 工具。已有 `qtmcp.zhishu_search` 调用无需先修改参数即可在知书升级后获得混合检索能力。新调用优先使用默认 `hybrid`；`keyword` 适合只要求字面匹配的查询。

阈值仅来自仓库内的模拟样本，不保证开放领域零误召回。尤其在经验很少、领域变化、跨语言或近似问题间，使用者仍需检查返回的原文与适用条件。返回条数可以少于请求条数。

### 查询日志

带服务器功能的构建（默认构建）会在本机数据目录的 `query-log.sqlite3` 中记录每次成功的 `search`、`retrieve` 和问答检索：时间、命令、模式、查询原文、筛选条件、kind、limit、命中的来源 ID/修订号/片段位置、命中数、耗时、策略版本、`retrieve` 是否降级及原因（与响应的 `degraded`/`degraded_reason` 相同），以及查询时统一索引是否尚未同步完成（`index_stale`）。日志默认开启，只写本机数据库，不发送到任何服务；默认保留 90 天、最多 2 万条，超出部分在下一次写入或后台启动时删除。查询原文可能包含敏感信息，可以随时关闭或清空。

```sh
# 最近 50 条；--zero-hits 只看没有结果的查询，--command search|retrieve 按命令筛选，翻页时把 next_before 传给 --before。
zhishu query-log --zero-hits --limit 20
# 开关、保留期和条数上限只能在本机修改；--clear 删除已有记录。
zhishu query-log-settings --disable
zhishu query-log-settings --enable --retention-days 30 --max-entries 5000
zhishu query-log-settings --clear
```

远程 RPC 只开放只读的 `query_log`；各字段的含义见 [服务器接口](docs/api.md#查询日志)。

## 桌面端与安装

桌面端支持搜索、项目/标签筛选、分页浏览、正文与 JSON 复制、新增、覆盖纠错、评分和确认删除。中文字体随程序内置；数据库和模型工作在后台，界面不等待推理。编辑后默认取消旧评分。设置中可下载或离线导入模型。

### 本机 APP 目录部署

Linux 发布包无需源码或 Rust 即可安装。解压后在包目录执行：

```sh
# 安装两个发布二进制，并自动创建应用菜单、桌面图标和 ~/.local/bin 命令入口。
./bin/zhishu install
```

也可执行等价入口 `./install.sh`；两者均支持 `--prefix /绝对路径` 指定程序安装位置，默认目录为 `$XDG_DATA_HOME/zhishu-app`（未设置时为 `~/.local/share/zhishu-app`）。`zhishu` 与 `zhishu-desktop` 必须在同一目录，发布包附带的动态库也需保留；图标及桌面入口模板已内置二进制，不需要另找图标文件。返回 JSON 中 `status="ok"` 表示安装成功，`application_entry`、`desktop_entry` 给出入口位置。若桌面禁用则只创建菜单入口；桌面环境不支持自动信任时，按 `warnings` 提示右键选择“允许运行”。终端 PATH 未包含 `~/.local/bin` 时会提示补充，也可直接使用返回的 `cli` 绝对路径。

安装不下载模型，知识库仍使用系统用户数据目录；首次使用在桌面设置中下载/导入模型，或运行 `zhishu init`。重复安装保留已有知识和模型。下面的源码部署命令用于固定使用 APP 目录内 `data/` 的本机部署：

```sh
# 在源码项目内执行；安装 release 产物并离线导入已经校验过的模型。
cargo xtask deploy-local --prefix /home/qingteng/APP/zhishu --model-dir .local/validation/model
# 安装后的固定入口，AI 可从任意工作目录调用，输出 JSON。
/home/qingteng/APP/zhishu/zhishu search '需要检索的问题'
```

`/home/qingteng/APP/zhishu/zhishu` 与 `zhishu-desktop` 是启动入口，固定使用同目录 `data/` 中的模型与知识库；`bin/` 保存实际二进制。部署工具会在 `~/.local/bin` 创建快捷命令，在应用菜单和系统桌面创建图标，更新程序时保留已有数据。终端 PATH 包含 `~/.local/bin` 时，也可直接运行 `zhishu search '问题'`。不要把测试库或性能测试数据导入正式库。

开发工具统一使用 Rust 的 `cargo xtask`，部署、打包和端到端验证均通过该入口执行。本机打包：`cargo xtask package`（先完成 release 构建）。生成物位于 `dist/`，校验值来自实际生成的文件：

| 系统 | 交付形式 | 安装与 CLI |
|---|---|---|
| Linux | `.deb`、`.tar.gz` | deb 自带应用菜单图标；便携包执行 `./bin/zhishu install`（或 `./install.sh`），自动配置应用菜单、桌面图标及 CLI 入口 |
| Windows | NSIS 安装程序、`.zip` | 安装程序提供开始菜单入口并加入用户 PATH；重新打开终端使用 `zhishu` |
| macOS | `.app/.dmg` | 将“知书.app”放入 Applications；CLI 位于 `/Applications/知书.app/Contents/MacOS/zhishu` |

Windows 打包需要 NSIS，macOS 打包需要系统 `hdiutil`。macOS 使用本机 ad-hoc 签名，不包含开发者证书公证；Windows 安装包未签商业证书。跨平台构建流程在 [.github/workflows/build.yml](.github/workflows/build.yml)，配置存在不代表已在对应系统运行验证。

本机生成的 Linux 包需要 glibc 2.39 或更高版本，打包工具从实际二进制符号中计算最低版本并写入 deb 依赖。Windows 正式构建使用 MSVC；ONNX Runtime 没有该版本的 Windows GNU 预编译发行包。更新程序前先执行 `zhishu daemon stop`，再替换安装文件；知识数据保存在独立目录。

## 兼容经验接口的技术取舍

- **单库事务**：rusqlite 内置 SQLite + sqlite-vec + FTS5；正文、评分、分块和索引同事务提交，WAL + `synchronous=FULL`。选择一致性和本地部署简洁性。
- **精确检索**：持久化仍为 384 维 float32 BLOB；首次语义查询加载精简的文档元数据和归一化向量，热查询在内存中计算全部符合条件的分块，不量化、不使用 ANN。只读取最终命中文档的完整正文。数据库变更使缓存刷新，本进程评分直接更新缓存；外部连接的提交通过 SQLite `data_version` 检测。每次搜索在同一读事务中读取索引、全文匹配和正文。耗时及缓存内存随分块数增长，十万条长文不等于十万个向量；无需迁移数据库或重新生成向量。
- **模型复用**：固定 E5-small 模型、tokenizer、校验值、前缀和切块策略；CPU 推理两线程并关闭空闲自旋，最近 128 个查询向量使用有界 LRU 缓存；tokenizers 用 `vendor/` 中打过补丁的 0.23.2（Unigram 前缀树改为紧凑数组，tokenizer 内存约 250 MB 降到约 50 MB，分词不变，说明见 [vendor/README.md](vendor/README.md)）；不缓存搜索结果，评分、纠错和删除立即参与下一次经验检索。向量化不调用外部模型服务；服务器版问答的模型调用与外发范围见 [服务器文档](docs/server.md)。
- **共享后台**：Unix 文件 socket / Windows 命名管道，当前用户访问；文件锁保证单实例，CLI 和桌面使用同一协议。数据库文件应放在本机磁盘，不支持通过网络共享目录实现多人并发。
- **维护语义**：覆盖纠错、无历史；修订号阻止过期覆盖；人工/AI 评分与检索相关性、来源证据分离。

## 验证

```sh
cargo test --workspace --all-features
cargo clippy --workspace --all-targets --all-features -- -D warnings
(cd web && bun test)
# 真实模型长正文验证：先初始化本项目的专用验证目录。
./target/release/zhishu --data-dir .local/validation init
cargo test --test embedding -- --ignored
# 打过补丁的 tokenizers（vendor/README.md）与上游 0.23.2 的分词逐个 token 一致。
cargo test --test tokenizer -- --ignored
# 网页服务的导入与问答（本地模拟 Chat Completions 流式接口）；模型目录也可用 ZHISHU_TEST_MODEL_DIR 指定。
cargo test --test server -- --ignored
# 通过实际 CLI 验证写入、检索、纠错、评分和删除，验证数据会清理。
cargo xtask smoke --binary target/release/zhishu --data-dir .local/validation --model-dir .local/validation/model --output .local/cli-smoke.json
# 在项目内的隔离目录验证部署及重复部署保留数据，不修改正式安装。
cargo test -p xtask deployment_preserves_data_and_uses_isolated_desktop_locations -- --ignored
# 真实模型标注检索评估；--calibrate 只在标定集上选择门槛。
cargo run --release --example evaluate -- --model-dir .local/validation/model --output .local/retrieval-report.json
# 统一检索 retrieve（默认与 keyword=true）和旧 search 的标注评测：合成中英文文档 + 经验，在临时目录建库。
cargo run --release --example evaluate_retrieve -- --model-dir .local/validation/model --output .local/retrieve-report.json
# 加评 retrieve.rerank 路线；--rerank-calibrate 只用标定集确定无关门槛，--rerank-model 换用 src/rerank.rs 里登记的其他候选模型（如 jina-reranker-v2-base-multilingual）对比。
cargo run --release --example evaluate_retrieve -- --model-dir .local/validation/model --rerank .local/validation/rerank-model --rerank-calibrate --output .local/retrieve-rerank-report.json
# 合成规模性能测试：包含查询向量化，不使用查询向量缓存。模板正文 + 独立扰动向量，不冒充真实经验。
# --scenario 为 search（默认）或 retrieve（需要 server 功能）；报告 P50/P95、冷启动（模型加载、打开索引、第一次查询）、RSS 和硬件。retrieve 的合成条目逐条写入统一索引（每条一次向量表提交，每 500 条合并一次），10 000 条约 6–7 分钟；数据目录可以重复使用。retrieve 加 --no-vector-matrix 时精确向量检索不用内存副本、改由 Lance 扫描，用于前后对比。
cargo run --release --example benchmark -- --data-dir .local/benchmark --model-dir .local/validation/model --entries 100000 --queries 30 --output .local/benchmark.json
cargo run --release --example benchmark -- --data-dir .local/benchmark-retrieve --model-dir .local/validation/model --entries 100000 --scenario retrieve --limit 10 --output .local/benchmark-retrieve.json
# 测已有数据目录（只用副本，不要指向正式库）：--existing 不加合成条目，--queries-file 是查询字符串的 JSON 数组。
cargo run --release --example benchmark -- --data-dir .local/data-copy --model-dir .local/validation/model --existing --scenario retrieve --limit 10 --queries-file my-queries.json
```

测试覆盖持久化、索引替换/删除、注入失败后的回滚、修订冲突、评分顺序、过滤与分块去重、关键词漏召回与错误码误匹配、摘要字节边界、缓存对本地及外部写入的可见性、余弦结果与 SQLite 的数值对照、协议边界、并发启动、进程终止后的持久化及空闲退出。`tests/context.rs` 覆盖 `retrieve` 与 `context` 操作返回的相邻分块（文首、文尾、跨版本、合并后的命中），`tests/dedup.rs` 覆盖同来源重叠合并、跨来源去重和 tags 顺序不同的导入去重，向量索引的重训触发与召回自检用合成向量在 `src/knowledge/vectors.rs` 的单元测试中验证。`tests/server.rs` 在进程内启动网页服务（本机回环地址、临时数据目录），覆盖令牌与会话鉴权、跨来源写入、`--trusted-proxy`、RPC 白名单、统一错误结构与远程 CLI 错误码、v2→v3 迁移、无模型时的关键词检索与降级为全文检索的 `retrieve`；导入及问答（正常完成、代码中的方括号、取消、模型报错、客户端中途断开）需要真实模型。网页引用规则与服务端共用 `web/src/citation-cases.json`，由 `bun test` 检查。真实模型测试与普通存储测试分开，模型缺失时不会伪造语义测试通过。

检索样本在 [assets/retrieval-fixtures.json](assets/retrieval-fixtures.json)，由人工编写的技术经验和标注组成；评估查询与标定查询不同，评估集在调试过程中已被观察过，因此属于回归集，不作为独立泛化能力证明。性能目标为十万向量热查询 P95 ≤500 ms、后台稳定 RSS ≤1.5 GiB、空闲 CPU <1%，实测报告须同时记录硬件、数据构造和运行方式。

统一检索样本在 [assets/retrieve-fixtures.json](assets/retrieve-fixtures.json) 和 [assets/retrieve-fixtures/](assets/retrieve-fixtures/)，全部为合成资料：8 篇中英文 Markdown/TXT 文档（含章节，每篇切成多个片段）和 22 条经验（上述 16 条，加 6 条与留出集一同加入的经验）。标注写明期望的来源，以及期望的章节（`section`）或必须出现在命中片段里的原文（`anchor`），运行前会先核对标注确实存在于索引位置中。查询分为标定集 `calibration`（只用于选择门槛）、评测集 `evaluation` 和留出集 `holdout_*`（如 `holdout_p2_lexical`，在相应阶段改动之前写成，只报告、不用于调参），各集合的查询互不重复。`evaluate_retrieve` 报告 Recall@5/@10、MRR（按期望类型、查询类别、语言分组，另用 `kind=document|experience` 筛选各跑一遍）、无关查询的空结果率、P50/P95 延迟（含查询向量化，不含 IPC）及多轮结果是否一致，并记录硬件、样本规模、策略版本和源码提交。`--fixtures` 换用其他标注文件；`--data-dir` 先复制已有数据目录的 `knowledge.sqlite3` 和 `vectors/` 再评测，不写入原目录，后台进程运行时拒绝执行。此时标注文件只写 `calibration`/`evaluation` 查询，`source` 填真实的来源 ID：

```sh
cargo run --release --example evaluate_retrieve -- --model-dir .local/validation/model --data-dir ~/.local/share/zhishu --fixtures my-labels.json --output .local/retrieve-real.json
```

字体使用 Droid Sans Fallback，授权及归属见 `assets/FONT-LICENSE.txt`、`assets/FONT-NOTICE.txt`；模型文件遵循其上游 MIT 授权。

### 本地实测记录（2026-10-16）

环境：Linux x86_64、Intel i5-13400、Rust 1.99.0、release 构建，CPU 推理 2 线程。完整数字与验证范围见 [assets/validation-report.json](assets/validation-report.json)。

| 项目 | 结果与范围 |
|---|---|
| 真实模型检索回归 | 16 个正例均返回目标经验；6 个无关查询均为空；仅针对固定模拟回归集 |
| 十万向量核心检索 | 30 次热查询，P95 约 292 ms，包含查询向量化和数据库筛选 |
| 十万向量实际 CLI | 同一 SQLite 问题重复 30 次热查询，P95 约 306 ms；冷启动首次查询约 2.69 秒 |
| 后台资源 | 实际 CLI 测试后 RSS 约 1.13 GiB；10 秒空闲采样约 0.2% 单核 CPU |
| CLI 端到端 | 真实模型初始化、写入、两种检索、纠错、评分、冲突拒绝、重启持久化、删除通过 |
| 桌面端 | Linux 原生启动、中文显示、截图和正常退出通过；不扩大为全部鼠标交互已实测 |
| Windows | 已通过跨平台 Rust 静态检查；跳过 GNU 目标缺失的 ORT 发行库下载，不代表链接/原生运行通过 |
| macOS | 已提供原生构建及打包流程，当前环境未执行 |

规模数据来自 16 个正文模板及独立扰动的向量，不是十万篇真实独立经验。原生 Windows/macOS 安装包及实机交互仍需要对应平台流水线或设备验证。


### 混合搜索实测记录（2026-10-22）

默认 `hybrid` 和旧 `semantic` 调用均使用混合检索。相同本机环境、相同数据库，各项热查询 60 次；核心检索包含每次查询向量化，CLI 测试包含进程启动和 IPC。完整结果、源码及二进制校验值见 [搜索验证报告](assets/search-validation-report.json)。

| 项目 | 修改前 | 修改后 |
|---|---:|---:|
| 十万向量核心检索 P95 | 334 ms | 95 ms |
| 实际 CLI 多种问题轮换查询 P95 | 487 ms | 102 ms |
| 实际 CLI 同一问题重复查询 P95 | 337 ms | 78 ms |
| 项目筛选 CLI P95 | 137 ms | 60 ms |
| 字面关键词 CLI P95 | 40 ms | 42 ms |
| 冷启动首次 CLI 查询 | 3.10 s | 2.78 s |
| CLI 后台 RSS | 1.14 GiB | 1.30 GiB |

42 条模拟查询中，33 条相关查询命中标注文档，9 条无关/不存在标识符的查询返回空结果。工作区 29 项测试、单独运行的真实模型长文测试、Clippy 和实际 CLI 混合检索回归通过；新增验证覆盖两路召回、旧 `semantic` 参数兼容及热查询后的纠错、评分、删除。评估直接统计实际返回内容，不二次过滤掩盖误召回。

CLI 性能复测使用 [examples/benchmark_cli.rs](examples/benchmark_cli.rs)，`--data-dir` 必须指向已准备好的独立性能测试库（`knowledge.sqlite3` 与核心测试同源，`model/` 为已校验模型），不要指向正式库：

```sh
cargo run --release --example benchmark_cli -- --binary target/release/zhishu --data-dir .local/benchmark-cli --queries 60 --output .local/search-after-cli.json
```

以上为本机模拟数据验证；未验证生产知识库、并发压力和原生跨平台运行。缓存以额外内存换取热查询速度，首次加载和内容变更后重建索引仍有开销。本机已于 2026-10-22 更新 `/home/qingteng/APP/zhishu`，原有 5 条经验、22 个分块及经验内容保持不变；实际 `qtmcp.zhishu_search` 的旧 `semantic` 调用已验证混合检索命中及不存在标识符返回空结果。部署记录见上述搜索验证报告。

### 检索评测基线（2026-12-10）

环境：Linux x86_64、Intel i5-13400（16 逻辑核，31.1 GiB）、Ubuntu 24.04.1、rustc 1.100.1、release 构建，CPU 推理 2 线程，固定 multilingual-e5-small 模型。被测分支只新增查询日志，检索与排序逻辑同 main `37d6e84`。样本全部为合成：6 篇文档（27,115 字节）+ 16 条经验，统一索引 48 个片段（文档 32、经验 16）；标定集 36 条、评测集 47 条查询，各含 7 条无关查询。延迟为进程内单次调用，含查询向量化，不含 IPC；两个集合的查询各跑 3 轮后合并统计，3 轮结果完全一致。完整数字见 [assets/retrieve-baseline-report.json](assets/retrieve-baseline-report.json)；同一提交上旧 `evaluate` 的门槛与断言不变且全部通过，见 [assets/search-baseline-report.json](assets/search-baseline-report.json)。

| 路径 | 正例（标定/评测） | R@5 | R@10 | MRR | 无关查询返回空 | P50 / P95 |
|---|---:|---:|---:|---:|---:|---:|
| `retrieve` 默认 | 29 / 40 | 0.931 / 0.925 | 0.966 / 0.950 | 0.900 / 0.916 | 1/7、4/7 | 14.1 / 19.9 ms |
| `retrieve` `keyword=true` | 29 / 40 | 0.069 / 0.100 | 0.069 / 0.100 | 0.069 / 0.100 | 7/7、7/7 | 3.5 / 5.7 ms |
| `search` 混合（仅经验） | 13 / 18 | 0.846 / 0.889 | 0.846 / 0.889 | 0.846 / 0.889 | 5/7、7/7 | 8.1 / 9.9 ms |
| `search` 关键词（仅经验） | 13 / 18 | 0 / 0 | 0 / 0 | 0 / 0 | 7/7、7/7 | 0.11 / 0.13 ms |
| 阶段 1 修复后：`retrieve` 默认 | 29 / 40 | 0.966 / 0.975 | 1.000 / 1.000 | 0.918 / 0.966 | 1/7、4/7 | 12.9 / 18.2 ms |
| 阶段 1 修复后：`search` 混合（仅经验） | 13 / 18 | 0.923 / 0.944 | 0.923 / 0.944 | 0.923 / 0.944 | 5/7、7/7 | 7.8 / 9.5 ms |
| 阶段 2 后：`retrieve` 默认 | 34 / 40 | 0.971 / 0.975 | 0.971 / 0.975 | 0.895 / 0.958 | 14/17、7/7 | 13.4 / 18.5 ms |
| 阶段 2 后：`search` 混合（仅经验） | 17 / 18 | 1.000 / 0.889 | 1.000 / 0.889 | 0.971 / 0.889 | 6/17、5/7 | 8.0–8.1 / 9.7–9.8 ms |

“阶段 2 后”两行与上面各行的测量条件不同：标定集已扩充到 51 条（17 条无关），语料扩充到 12 篇文档和 23 条经验；构建关闭了 LTO。同条件下与 main 的对比，以及各保留集的结果，见下文“阶段 2 合并后”。

`retrieve` 默认模式评测集按期望类型：只期望文档 22 条 R@10 0.909、MRR 0.886；只期望经验 5 条 R@5 0.8、R@10 1.0、MRR 0.829；同时期望文档和经验 13 条 R@10 1.0、MRR 1.0，两类来源覆盖 0.962。用 `kind` 筛选时，评测集 `document` 35 条 R@10 0.943、MRR 0.905，`experience` 18 条 R@10 1.0、MRR 0.963。

基线暴露的现有问题（本次未修改）：标识符后紧跟句末英文句点的 3 条查询全部返回空（如 `Explain SQLite busy_timeout.`、`Default value of max_connections.`），句末为全角问号或无标点的其他标识符查询都命中；无关查询的空结果率低，英文无关查询全部返回了结果；`keyword=true` 和关键词 `search` 对自然语言问句基本无结果；英文问中文经验时，排序落在英文文档之后（第 7、9 名）。以上只针对合成回归样本，不代表真实知识库的准确率。

阶段 1 修复后（2026-12-11，合并提交 `a2f5119`，同一台机器、同一份样本与标注，校验值不变）：完整数字见 [assets/retrieve-after-phase1-report.json](assets/retrieve-after-phase1-report.json)。上表“阶段 1 修复后”两行之外，`retrieve` `keyword=true` 和关键词 `search` 的召回与空结果率不变，P50/P95 分别为 3.5 / 5.6 ms 和 0.03 / 0.03 ms。旧 `evaluate` 的门槛与断言不变且全部通过，95 条观测的命中列表与基线完全相同。变化来源：

- 标识符后紧跟英文句点的 3 条查询（c28、e11、e38）现在都排第 1，原因是标识符锚点去掉了首尾的句子标点；评测集只期望文档的 22 条查询 R@10 由 0.909 升到 1.0。
- `search` 混合的 c12、e22 由空结果变为第 1 名：这两条英文问句含全角逗号和问号，语义门槛现在按文字构成选择，不再因非 ASCII 标点改用 0.880。
- 标识符锚点改为在整篇来源的当前版本中校验后，同一文档里不含该标识符的相关片段也能入选：9 条标识符查询的前 5 名出现了同文档的其他章节（7 条结果变多，c05、e08 的第 3 名换成另一章节）。其中 c19（`block_in_place 能在 current_thread 运行时里用吗`）的期望章节由第 1 名降到第 2 名：“运行时配置”章节只含 `current_thread`，以前因缺少 `block_in_place` 被排除，现在按文档校验通过且排序更高。这是唯一排名下降的查询。另有 c12 的第 5 名和两条无关查询（c36、e44）的返回内容变化，空结果数不变。
- 延迟：与基线二进制交替各跑 3 次，`retrieve` 默认 P50 为 14.0–14.7 ms 对 13.6–14.4 ms，`search` 混合扣除查询向量化后均为 0.1–0.15 ms，差异在运行间波动范围内。合并后第一次运行时机器负载较高（load average 约 30），P50 为 16.7 ms，未采用。

仍存在的问题：无关查询的空结果率不变（1/7、4/7，英文无关查询仍全部返回结果）；`keyword=true` 对自然语言问句仍基本无结果（评测集 40 条中 36 条为空）；英文问中文经验的排序不变（c25 第 9 名，e34 第 7 名）。

### 词法召回与按类型门槛（阶段 2，2026-12-11）

对比对象是基线 `4d2e11f`（main `80631b7` 加下述样本，检索逻辑与 main 相同）。

- 测量条件：同一台机器、同一份样本。两边都用 release、关闭 LTO、16 个 codegen unit 构建；这与上文基线报告的配置不同，延迟只在这两者之间比较，各交替运行 3 次（每次 3 轮）。
- 样本：8 篇文档和 22 条经验，统一索引 78 个片段。
  - 标定集 51 条（17 条无关）；
  - 评测集 47 条（7 条无关）；
  - 留出集 `holdout_p2_lexical` 66 条（20 条无关），在本阶段改动之前写成，只报告。
- 门槛只在标定集上选择，可由 `evaluate_retrieve --calibrate` 复现。完整数字见 [assets/retrieve-p2-lexical-report.json](assets/retrieve-p2-lexical-report.json)。

| 路径 | 版本 | R@10（标定 / 评测 / 留出） | MRR（标定 / 评测 / 留出） | 无关查询返回空 | P50 / P95 |
|---|---|---:|---:|---:|---:|
| `retrieve` 默认 | 基线 | 0.941 / 1.000 / 0.891 | 0.863 / 0.965 / 0.687 | 1/17、4/7、0/20 | 13.1–13.4 / 17.4–18.1 ms |
| `retrieve` 默认 | 阶段 2 | 0.971 / 0.975 / 0.957 | 0.904 / 0.963 / 0.893 | 17/17、7/7、14/20 | 13.3 / 17.8–18.2 ms |
| `retrieve` `keyword=true` | 基线 | 0.059 / 0.100 / 0.065 | 0.059 / 0.100 / 0.065 | 全部为空 | 3.8–3.9 / 5.8–5.9 ms |
| `retrieve` `keyword=true` | 阶段 2 | 0.294 / 0.225 / 0.304 | 0.294 / 0.225 / 0.304 | 全部为空 | 3.0–3.1 / 5.3 ms |
| `search` 混合（仅经验） | 基线 | 1.000 / 0.889 / 0.833 | 0.971 / 0.889 / 0.833 | 4/17、5/7、3/20 | 7.8–7.9 / 9.1–9.6 ms |
| `search` 混合（仅经验） | 阶段 2 | 1.000 / 0.889 / 0.833 | 0.971 / 0.889 / 0.833 | 6/17、5/7、5/20 | 7.9–8.0 / 9.4–9.5 ms |
| `search` 关键词（仅经验） | 基线 | 0 / 0 / 0 | 0 / 0 / 0 | 全部为空 | < 0.1 ms |
| `search` 关键词（仅经验） | 阶段 2 | 0.059 / 0.056 / 0.167 | 0.059 / 0.056 / 0.167 | 全部为空 | < 0.1 ms |

延迟、内存与旧 evaluate：
- `retrieve` 默认和 `search` 混合的延迟差在运行间波动范围内，`keyword=true` 因只查询内容词而变快。
- 峰值内存两边均约 1.50 GB。
- 导入合成语料的时间从 6.3–7.2 s 增至 7.1–7.8 s：向量前缀加入了标题路径、适用条件和标签。
- 旧 `evaluate` 的门槛与断言不变且全部通过，三组指标与基线报告相同。

变化来源（详见 docs/architecture.md ADR-005）：
- 统一分词：旧 `search` 与 `retrieve` 共用 jieba（开 HMM）、自动领域词典、英文轻量词干和一张停用词表。
- 全文候选准入后再按 RRF 融合：无关查询不再因为碰巧命中一两个词而返回结果。
- `keyword=true` 只要求全部内容词。
- 版本号和错误码按硬标识符处理。
- 经验的适用条件和标签、文档的标题路径写入索引。
- 语义门槛按片段类型、查询文字和片段文字分 8 格标定。

仍存在的问题：
- 7 条正例比基线差：c14、e23、lx23、lx46 不再返回期望片段（lx23 在基线是第 6 名）；c26、c49、lx22 下降一名。原因都是语义门槛与覆盖率准入：e5-small 对“相关但无答案”的问题给出的相似度与真实问题重叠。
- 英文问题在英文答案的相似度低于 0.863 时，可能被跨文字门槛（0.777）放入的无关中文片段排在前面。
- “经验 × 英文片段”两格没有标定正例，暂用同组文档的门槛。
- 留出集仍有 6/20 条无关查询返回结果。

### 相邻上下文与去重（阶段 2，2026-12-11）

对比对象是改动前的 `0b9b410`，候选为提交 `e00c812`；两者都不含上一节的词法与门槛改动。

- 样本：扩充为 10 篇文档（47,949 字节）+ 17 条经验，共 76 个片段。新增 12 条 `holdout_p2_context` 保留查询：6 条答案跨相邻分块，5 条命中近似重复的来源，1 条无关。
- 构建与运行：两份二进制都是关闭 LTO、16 个 codegen unit 的 release 构建，与前文 thin LTO 的基线报告不同。两者读取同一份样本文件，交替各跑 2 次，两轮的指标和前 5 名完全一致。
- 完整数字见 [assets/retrieve-p2-context-report.json](assets/retrieve-p2-context-report.json) 和 [assets/retrieve-p2-context-baseline-report.json](assets/retrieve-p2-context-baseline-report.json)。

| `retrieve` 默认 | 正例（标定/评测/holdout） | R@5 | R@10 | MRR | 无关查询返回空 | P50 / P95 |
|---|---:|---:|---:|---:|---:|---:|
| 改动前 `0b9b410` | 29 / 40 / 11 | 0.966 / 0.975 / 0.909 | 0.966 / 0.975 / 0.909 | 0.914 / 0.975 / 0.864 | 1/7、3/7、0/1 | 12.7–12.9 / 18.3–18.7 ms |
| 阶段 2 `e00c812` | 29 / 40 / 11 | 0.966 / 0.975 / 0.909 | 1.000 / 1.000 / 0.909 | 0.917 / 0.978 / 0.864 | 1/7、3/7、0/1 | 13.1–13.3 / 18.4–19.2 ms |

- **其他路径不变**：`keyword=true`、两条 `search` 路径和 `kind` 筛选的指标都不变。旧 `evaluate` 的门槛与断言不变且全部通过，两份二进制的输出除来源与环境外完全相同。
- **排名**：没有查询的排名下降。39 条观测的前 5 名有变化，全部来自合并与去重：
  - 同一来源相邻分块合并后，一条命中覆盖原来两三条的位置（例如 doc-http 的 3 个分块），空出的名额由排名更低的来源补上。
  - 英文问中文经验的 c25、e34 因此由前 10 名之外进入第 10、9 名。
- **重复**：前 10 条中重复来源占的条数，标定集由 5 降到 0，holdout 由 11 降到 2。
  - 剩下的 2 条来自一对标注过的近似重复片段：`cache-penetration-copy` 与 `doc-cache-reprint` 的“缓存穿透”一节。两者余弦相似度 0.9668，低于 0.97，且改写后文本规则也匹配不上。
  - holdout 的来源覆盖率（只统计 hits，不统计 duplicates）随之下降，近似重复类由 0.8 降到 0.433。原因是重复来源按设计移入了 `duplicates`。
- **答案可见**：holdout 的 6 条跨分块查询，看前 1 条命中的 excerpt 和 context 是否同时含两处原文。
  - 比例由 0.5 升到 0.833（context=0），因为两段原文分处的相邻分块被合并成一条命中。context=1、2 时同为 0.833。
  - 剩下的 hc02，期望来源排在第 2。
- **响应大小**（每次查询序列化结果的平均字节数）：
  - context=0：标定 13,213→13,076，评测 12,665→12,448，holdout 15,430→15,943。
  - 只去掉“拼接下一分块”时（合并门槛 0.5 的试验），平均减少 6–10%。门槛改为 0.1 后，同时命中的相邻分块重新合并为一条，体积基本回到原来的水平。
  - context=1 约为改动前的 1.9 倍，context=2 约为 2.5–2.6 倍。
- **延迟与内存**：`retrieve` 默认 P50 多 0.2–0.6 ms，来自读取向量和去重比较。其他路径的延迟不变。两者的峰值 RSS 都是 1.43 GiB。
- **去重门槛的依据**（`--dedup-stats`）：
  - 标注过的 6 对近似重复，余弦 0.9668–0.9925，识别出 5 对。
  - 其余 2,677 对跨来源片段：中位数 0.856，P99 0.928。最高的 0.9715 是 doc-cache 与它的转载改写的开头，实际也是重复，只是没有标注；其次为 0.9545。
  - 相邻分块的重叠占较短一段的比例：最小 0.153，中位数 0.256。
- **未覆盖的部分**：样本只有 76 个片段，远少于建 IVF 索引的 50 000 行，查询都是精确扫描。向量索引的建立、重训与召回自检由 `src/knowledge/vectors.rs` 中使用合成向量的单元测试验证，不在这项评测之内。

### 本地重排评测（阶段 2，2026-12-11）

同一台机器、同一份样本，另加新的保留集 `holdout_p2_rerank`（16 条中英文各半的难无关查询：话题相近但知识库没有答案，如 PostgreSQL 的 WAL、SQLite FTS5 分词器；16 条换说法的语义查询）。保留集在写重排代码之前提交，门槛只用标定集确定，保留集和评测集只用于报告。release 构建（仓库默认的 thin LTO），评测进程用 `taskset -c 8,10` 限定在两个物理核上，ONNX Runtime 两线程，测量时机器空闲（load average 约 2），每条查询跑 1 轮。重排候选 30 条，打分文本为标题 + 片段（最多 4 KiB、512 tokens），批大小 8。“增量”是同一查询 `rerank=true` 与默认检索的耗时差，包含扩大候选的融合和模型打分；加载时间包含 1.1 GB 模型文件的 SHA-256 校验。完整数字见 [assets/retrieve-rerank-report.json](assets/retrieve-rerank-report.json)（bge-reranker-base，`--rerank-calibrate`，标定结果与固定门槛 -5.888 一致）。

| 路线 | 集合 | R@5 | R@10 | MRR | 无关查询空结果 | P50 / P95 |
|---|---|---|---|---|---|---|
| `retrieve` 默认 | 标定 / 评测 / 保留 | 0.966 / 0.975 / 0.750 | 1.000 / 1.000 / 0.812 | 0.918 / 0.966 / 0.682 | 1/7、4/7、0/16 | 13.6 / 19.0 ms |
| `rerank=true`，不设门槛 | 标定 / 评测 / 保留 | 1.000 / 1.000 / 0.750 | 1.000 / 1.000 / 0.812 | 0.983 / 0.988 / 0.728 | 1/7、4/7、0/16 | 增量 4,761 / 7,872 ms |
| `rerank=true`，门槛 -5.888 | 标定 / 评测 / 保留 | 1.000 / 1.000 / 0.688 | 1.000 / 1.000 / 0.688 | 0.983 / 0.988 / 0.656 | 7/7、7/7、8/16 | 增量 4,816 / 7,814 ms |

候选模型（两核；门槛按同一规则只用标定集计算；bge-reranker-base 以外的模型为不设门槛的运行，门槛效果用记录的 logit 离线重放，规则与 `--rerank-calibrate` 相同）：

| 模型 | 许可证 | 文件 | 增量 P50 / P95 | 常驻内存增加：加载后 / 查询后 / 释放后 | 保留集 R@5、MRR：不设门槛 → 设门槛 | 门槛 logit | 设门槛后评测集、保留集无关查询空结果 |
|---|---|---|---|---|---|---|---|
| BAAI/bge-reranker-base | MIT | 1.13 GB | 4.8 / 7.8 s | +1.34 / +1.65 / +0.65 GiB | 0.750、0.728 → 0.688、0.656 | -5.888 | 7/7、8/16 |
| jina-reranker-v2-base-multilingual | CC-BY-NC-4.0 | 1.13 GB | 5.0 / 8.2 s | +1.34 / +2.15 / +0.42 GiB | 0.688、0.665 → 0.438、0.445 | -1.157 | 6/7、10/16 |
| 同上 int8 量化 | CC-BY-NC-4.0 | 0.30 GB | 2.6 / 4.1 s | +0.57 / +1.27 / +0.18 GiB | 0.625、0.630 → 0.375、0.354 | -0.898 | 6/7、14/16 |
| BAAI/bge-reranker-v2-m3（第三方 ONNX 转换 rozgo/bge-reranker-v2-m3） | Apache-2.0 | 2.29 GB | 15.2 / 24.9 s | +1.43 / +1.89 / +1.45 GiB | 0.875、0.734 → 0.688、0.641 | -4.235 | 7/7、11/16 |

结论：

- **默认关闭。** 所有候选模型在两核上的 P95 增量都是数秒（最快的 int8 也有 4.1 s），远超 300 ms 的预算；模型加载后常驻内存增加 0.6–1.4 GiB，打分时更高；评测进程加载前已有约 1.2 GiB，合计超出前文后台稳定 RSS ≤1.5 GiB 的目标。需要时按请求传 `rerank=true`，或在本机用 `zhishu rerank-settings --enable` 打开。
- **启用时用 bge-reranker-base。** 标定集与评测集上它把排序提到 R@5 1.0（英文问中文经验的 c25、e34 都从第 9、7 名升到第 1 名），门槛清空了标定集和评测集全部 14 条无关查询；保留集上不设门槛时 R@5 不变、MRR 0.682 → 0.728。jina-reranker-v2 评测集 MRR 略高（1.000），但许可证不允许商用，且它的 logit 区间很窄，同一规则算出的门槛把保留集一半的语义查询也删掉了；int8 版本更快，质量最差。bge-reranker-v2-m3 不设门槛时保留集最好（R@5 0.875），设门槛后与 bge-reranker-base 相同（0.688），但两核 P95 增量 24.9 s、文件 2.29 GB，且只有第三方 ONNX 转换。
- **门槛的代价。** 设门槛后保留集 R@5 从 0.750 降到 0.688：p2r-s07（“上游让我们慢一点，要等多久再调用”）的正确片段排第 1，但 logit 只有 -6.25，被门槛删除；p2r-s12（“截取用户昵称的前几个字时程序直接崩了”）在重排后已降到第 7 名（-6.16），也被删除。另有 e25、p2r-s04 由第 1 名降到第 2 名（模型把“消息去重”经验排在含“分区键”的片段前、把消息队列文档的开头片段排在连接池泄漏经验前）。没有其他查询的排名下降。
- **难无关查询仍有一半返回结果。** 门槛清空了保留集 8/16 的难无关查询（英文 6/8，中文 2/8）。剩下的多是与库中资料共享关键概念的问题：p2r-n02（PostgreSQL 复制槽占着 WAL）对 SQLite WAL 章节的 logit 为 2.26，高于多数真正相关的保留集查询；cross-encoder 不能区分“同一术语、不同产品”。
- `kind` 筛选只对默认和关键词路线复跑；重排路线按期望类型分组的结果见报告的 `by_expected_kind`（只期望经验的查询 R@5 在标定、评测集从 0.75、0.8 升到 1.0）。
- 空闲 300 秒释放模型后，常驻内存没有完全回到加载前（bge-reranker-base 多 0.65 GiB，bge-reranker-v2-m3 几乎没有回落）。原因未进一步定位，可能是内存分配器保留的堆；后台进程空闲退出时全部归还。

### 阶段 2 合并后（2026-12-11）

三个分支按 lexical、context、rerank 的顺序合并为 `merge/phase-2`，代码提交 `22beed6`。

- **对比对象**：`4d2e11f`。它是 main `80631b7` 加上“评测程序支持任意 `holdout_*`”一项，检索逻辑与 main 相同。
- **样本**：两边读取同一份合并后的样本：12 篇文档（52,755 字节）、23 条经验、106 个片段。共 5 个集合：
  - 标定集 51 条；
  - 评测集 47 条；
  - `holdout_p2_context` 12 条；
  - `holdout_p2_lexical` 66 条；
  - `holdout_p2_rerank` 32 条。
- **构建与运行**：两边都是关闭 LTO、16 个 codegen unit 的 release 构建，交替各跑 2 次，每次 3 轮。各次、各轮的指标、名次和前 5 名完全一致。
- **完整数字**：见 [assets/retrieve-after-phase2-report.json](assets/retrieve-after-phase2-report.json)，带 `--dedup-stats`。

| `retrieve` 默认 | 正例 / 无关 | R@5 | R@10 | MRR | 无关查询返回空 |
|---|---:|---:|---:|---:|---:|
| 标定 | 34 / 17 | 0.912 → 0.971 | 0.912 → 0.971 | 0.838 → 0.895 | 1 → 14 |
| 评测 | 40 / 7 | 0.975 → 0.975 | 0.975 → 0.975 | 0.963 → 0.958 | 3 → 7 |
| `holdout_p2_context` | 11 / 1 | 0.909 → 0.818 | 0.909 → 0.818 | 0.818 → 0.818 | 0 → 1 |
| `holdout_p2_lexical` | 46 / 20 | 0.717 → 0.935 | 0.804 → 0.935 | 0.669 → 0.873 | 0 → 12 |
| `holdout_p2_rerank` | 16 / 16 | 0.688 → 0.438 | 0.813 → 0.500 | 0.623 → 0.273 | 0 → 5 |

其他路径：

- **`retrieve` `keyword=true`**：R@5 在标定、评测、`holdout_p2_lexical` 上分别从 0.059、0.100、0.065 升到 0.294、0.225、0.304，`holdout_p2_context` 从 0 升到 0.091，`holdout_p2_rerank` 仍为 0。无关查询全部为空。
- **`search` 混合（仅经验）**：召回只在 `holdout_p2_context` 上变化，R@5 从 0.5 升到 1.0（共 2 条正例）。无关查询返回空：标定集 4/17 → 6/17，`holdout_p2_lexical` 3/20 → 5/20，`holdout_p2_rerank` 0/16 → 1/16。
- **`search` 关键词**：R@5 在标定、评测、`holdout_p2_lexical` 上为 0.059、0.056、0.167（原来都是 0）。
- **旧 `evaluate`**：门槛与断言不变且全部通过，三组指标与 [assets/search-baseline-report.json](assets/search-baseline-report.json) 相同。

延迟与内存：

- `retrieve` 默认的 P50 / P95 从 12.5–12.6 / 17.1 ms 升到 13.4 / 18.5 ms。只含单个分支时，在同一份样本上分别为 13.2 / 18.1 ms（lexical）和 13.4 / 18.2 ms（context），增加主要来自去重时读取向量和比较。
- `keyword=true` 和 `search` 的延迟不变。
- 峰值 RSS 两边都是 1.50 GB；导入合成语料从 10.0–10.2 s 增至 11.0 s。

与各分支单独运行（同一份样本）比较：

- **词法分支**：只有 `holdout_p2_lexical` 低于单独运行：R@5 0.935 对 0.957，MRR 0.873 对 0.895，差别全在 lx26 一条。
  - lx26 的标注要求片段正文含“分区键”，这段原文在 doc-mq 的下一个分块里。
  - main 和词法分支把下一个分块拼进每条命中的 `excerpt`，doc-mq 的开头片段因此算命中。相邻上下文改动把相邻分块移到 `context` 字段，同一片段现在仍排第 1，但只有请求 `context=1` 时才带出那段原文。
  - 评测集 MRR 0.958 比单独运行的 0.956 略高：e34 由第 4 名升到第 3 名，原因是重复的 doc-restore 片段被合并。
- **相邻上下文分支**：
  - 前 10 条中的重复来源：`holdout_p2_context` 都是 2 条；单独运行时另外两个保留集各有 1 条，合并后为 0。
  - 每次查询的平均响应在 context=0 时为 5.1–8.1 KB，单独运行时为 11–15 KB，因为词法准入返回的命中更少。
  - “答案可见”下降。6 条跨分块查询中，前 10 条同时显示两处原文的比例：context=0 时从 1.0 降到 0.5，context=1 时为 0.667。
  - hc04、hc06 不再返回期望片段，见 ADR-005“换说法查询的代价”。
  - hc01 的相邻分块未被准入，所以不再并入第 1 条命中；context=1 时可见。
  - hc02 的期望来源由第 2 名升到第 1 名。
- **重排分支**：两边各跑一次 `--rerank`（bge-reranker-base，固定门槛 -5.888，候选 30，两线程），读取同一份样本。

  | `retrieve` `rerank=true` | 重排分支单独 | 合并后 |
  |---|---:|---:|
  | 标定 R@5 / MRR / 无关为空 | 1.000 / 0.971 / 8/17 | 0.971 / 0.971 / 16/17 |
  | 评测 R@5 / MRR / 无关为空 | 1.000 / 0.975 / 6/7 | 0.975 / 0.963 / 7/7 |
  | `holdout_p2_context` R@5 / MRR | 1.000 / 1.000 | 0.818 / 0.773 |
  | `holdout_p2_lexical` R@5 / MRR / 无关为空 | 0.957 / 0.928 / 5/20 | 0.913 / 0.880 / 15/20 |
  | `holdout_p2_rerank` R@5 / MRR / 无关为空 | 0.688 / 0.656 / 6/16 | 0.375 / 0.302 / 10/16 |
  | 比默认检索多出的耗时 P50 / P95 | 6.8 / 9.0 s | 0.8 / 6.5 s |

  - 重排只给准入后的候选重新排序，补不回被词法准入删掉的片段。所以合并后比重排分支单独运行时少召回的，主要就是上文与 main 比较时丢失的那些查询：c14、e23、hc04、hc06、lx23、lx26、lx46，以及 p2r-s06、s08、s09、s10、s15、s16。
  - 另外 lx25 在合并后被重排门槛删除；hc02、lx62 由第 1 名降到第 2 名，p2r-s04 由第 2 名降到第 3 名。
  - 词法准入后的候选更少，多出的耗时随之从数秒降到 P50 0.8 s，但 P95 仍有 6.5 s。默认关闭的结论不变。
  - 与合并后的默认检索相比，重排仍把标定集 MRR 从 0.895 提到 0.971（c26、c47、c49、c51 升到第 1 名）。代价是：
    - 多删掉两个保留集中的 lx25、p2r-s07 和 p2r-s13；
    - 让 e25、hc02、lx62、lx64 各降一名。

排名变化，与 main 比较：

- 27 条正例排名上升：`holdout_p2_lexical` 15 条、标定集 6 条、`holdout_p2_rerank` 3 条、`holdout_p2_context` 2 条、评测集 1 条。
- 19 条正例排名下降，除 lx26 外都来自词法准入（覆盖率和按类型的语义门槛）：
  - 标定集：c14 丢失，c26、c49 由第 1 名降到第 3 名。
  - 评测集：e23 丢失。
  - `holdout_p2_lexical`：lx23、lx46 丢失；lx26 丢失，原因见上文。
  - `holdout_p2_context`：hc04、hc06 丢失。
  - `holdout_p2_rerank`：p2r-s06、s08、s09、s10、s12、s15、s16 变为空结果；s01、s07 由第 1 名降到第 3 名，s04 由第 2 名降到第 5 名。

`evaluate_retrieve --calibrate` 在合并后的样本上输出 `matches_compiled: false`，程序仍用词法阶段标定的 `GATE`。原因、重新标定的代价，以及两个换说法保留集的损失，见 docs/architecture.md ADR-005 的“标定所用的语料”和“换说法查询的代价”。
