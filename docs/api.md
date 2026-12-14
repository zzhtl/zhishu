# 服务器接口与 AI 调用契约

所有业务接口位于 `/api/v1`。CLI 使用 `Authorization: Bearer <访问令牌>`；浏览器通过 `POST /api/v1/session` 交换 HttpOnly、SameSite=Strict 会话 Cookie。HTTPS 下 Cookie 同时带 Secure。写请求检查浏览器 Origin；不开放跨来源 CORS。

## HTTP 入口

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/health` | 无需登录的存活状态，不返回知识数据 |
| POST | `/api/v1/session` | JSON `{ "token": "访问令牌" }`；建立 12 小时会话 |
| GET / DELETE | `/api/v1/session` | 检查会话 / 退出 |
| POST | `/api/v1/rpc` | 带协议版本的业务操作，共用 CLI/IPC 类型 |
| POST | `/api/v1/imports` | multipart：`file` 文件与 `options` JSON；一次一个文件 |
| POST | `/api/v1/ask` | 知识问答，返回 SSE |
| POST | `/api/v1/messages/{id}/cancel` | 取消运行中的回答 |
| GET | `/api/v1/documents/{id}/original` | 下载当前修订的原始文件 |

RPC 请求和响应沿用协议版本 1：

```json
{
  "protocol_version": 1,
  "request_id": "调用方生成的请求标识",
  "operation": {
    "command": "retrieve",
    "request": {
      "query": "需要查找的问题",
      "filter": { "project": null, "tags": [] },
      "kind": null,
      "limit": 10,
      "keyword": false,
      "exact": false
    }
  }
}
```

响应为 `status=ok,data=...` 或 `status=error,error={code,message}`。空检索结果属于成功；运行错误不是“没有相关资料”。HTTP 分别使用 400、401、403、404、409、503 和 500 表示参数、认证、访问限制、不存在、修订冲突、暂不可用及内部错误。

所有 API 错误（包括认证失败、跨来源拒绝、请求体过大、未知路径和方法不匹配）都使用同一结构，带 `protocol_version` 和 `request_id`（无法关联请求时为空字符串）。HTTP 状态与错误码的对应：401 `unauthorized`，403 `forbidden`，404 `not_found`，405 `method_not_allowed`，413 `too_large`，429 `rate_limited`；请求体解析失败（415、422）为 `invalid_input`。

远程 CLI 优先按 HTTP 状态判断：401、403、413、429 分别输出 `unauthorized`、`forbidden`、`too_large`、`rate_limited`，即使反向代理返回的不是上述 JSON 结构；其他状态使用服务端返回的错误码，无法解析时才报 `unavailable`。这些错误的退出码均为 1。

## 可远程调用的操作

原有 `add/get/update/rate/delete/search/list/status` 保留；`search` 的返回、筛选和 `semantic` 兼容语义不变。`search` 按相关度优先排序，评分只在同一相关度档位内起作用，低于 30 分的结果排在未评分结果之后，规则见 README 的搜索说明。新操作如下：

经验写入先提交权威 SQLite 记录，再同步统一检索索引。若索引同步失败，接口会报错，但正文可能已保存；应先按原 ID 获取最新修订并查看 `index_status`，不要换一个 ID 重复添加。未同步的新修订不会让旧内容冒充当前证据。

查询与写入分开处理：`retrieve`、`search`、`get`、`list`、`documents`、`document`、`experience_summaries`、`context`、`index_status`、`status`、`jobs`（不重试时）等只读操作不等待导入、向量化、大的写入或后台维护。每个查询读到的是一个已提交的状态；写入返回成功后，之后开始的查询都能读到它（包括向量检索）。与查询同时进行的写入，可能被这次查询读到，也可能要到下一次查询才读到，但不会只读到一半。

| command | 主要字段 | data |
|---|---|---|
| `retrieve` | `request.query/filter/kind/limit/keyword/exact/context/rerank/excerpt_chars/fields/drop_weak` | `hits, elapsed_ms, indexing_pending, policy, degraded, degraded_reason, rerank_applied, rerank_reason, match_quality` |
| `context` | `chunk_id, before, after` | 分块所在来源的元数据、`chunk`、`before`、`after`、`more_before`、`more_after`；只读 |
| `documents` | `filter, offset, limit` | 文档元数据数组，limit 1–100 |
| `experience_summaries` | `filter, offset, limit` | 经验列表摘要，不传输整篇正文；正文仍通过 `get` 获取 |
| `document` | `id, offset` | 元数据、正文窗口、位置、`next_offset` |
| `delete_document` | `id, if_revision` | 删除确认 |
| `jobs` | `id`（可空）, `retry` | 最近 100 个任务或指定任务数组 |
| `conversations` | 无 | 最近 100 个会话 |
| `conversation` | `id, before`（可空） | 最近或指定消息之前的 20 条消息，按时间正序 |
| `delete_conversation` | `id` | 删除确认；运行中的会话须先停止回答 |
| `settings` | 无 | 模型配置，密钥仅返回 `has_api_key` |
| `save_settings` | `settings, clear_api_key` | 更新后的脱敏配置 |
| `index_status` | 无 | 文档/分块数、待处理工作、全文与向量重建进度、后台错误、索引维护状态及维护失败信息、向量索引参数和自检结果（`vector_index`） |
| `optimize_index` | 无 | `queued=true`；实际完成状态另查 |
| `query_log` | `request.before/limit/zero_hits/command`（均可省略） | `settings, total, entries, next_before`；只读 |

`retrieve.kind` 为 `document`、`experience` 或空；limit 为 1–50。每条证据含 `source_id/kind/revision/title/project/tags/excerpt/location`、排名值及可用时的向量相似度、人工评分和重排分数 `rerank_score`。`location.start/end` 是标准化完整正文的 UTF-8 字节范围，PDF 另有 1 开始的 `page`，Markdown 可以附带 `section`。以下字段为新增的可选字段，旧版服务的响应和已保存的问答引用中没有，应按 `null` 处理：`applicability`（经验的适用条件，文档或为空时为 `null`）、`score_reason`（经验评分理由，同上）、`updated_at_ms`（经验当前修订或文档当前版本的更新时间，UTC 毫秒）、`section_path`（Markdown 片段从最外层到所在小节的标题列表，没有标题时为 `null`）。引用和排序分数不代表内容已验证。

`excerpt` 是命中的分块本身，不再自动拼接下一个分块。同一来源中与已有命中重叠达到较短一段 10% 的分块（同一章节相邻的分块重叠 64 token，至少占 1/7）并入该命中，`excerpt` 和 `location` 扩展为两者的并集，合并后不超过 8192 字节。需要前后文时传 `context`（0–2，默认 0）：每条证据附带 `context.before` 和 `context.after`，各含至多 `context` 个相邻分块（`chunk_id/text/location`，按正文顺序），只取同一来源的同一版本，到正文开头或结尾为止。相邻分块与命中及彼此重叠的部分会被裁掉，不重复返回命中正文。`context=0` 时没有 `context` 字段。

两个可选字段用来缩小响应，不改变排序和命中：
- `excerpt_chars`（1–65536）：`excerpt` 超过这个字符数（Unicode 标量值）时截到该长度，并在这条证据上加 `excerpt_truncated=true`。`location` 仍是整个片段的范围，`context` 的相邻分块不截。
- `fields`：只返回列出的证据字段，可选 `citation`、`chunk_id`、`source_id`、`kind`、`revision`、`title`、`project`、`tags`、`excerpt`、`excerpt_truncated`、`location`、`relevance`、`relative_score`、`semantic_similarity`、`score`、`sources`、`applicability`、`score_reason`、`updated_at_ms`、`section_path`、`context`、`duplicates`、`rerank_score`。名字未知或列表为空时返回 `invalid_input`。只裁剪 `hits` 里的证据，响应的其他字段不变；列出 `excerpt_truncated` 才能看到截断标记。

两者都省略时，响应只多出下面的 `match_quality` 和 `relative_score`，`excerpt_truncated` 字段不出现。CLI 对应 `--excerpt-chars` 和 `--fields`（逗号分隔）。

`match_quality` 说明最好的证据与问题的匹配程度，取值固定为 `strong`、`weak`、`none`，以后不改名、不增减：
- `strong`：至少一个片段与问题的语义相似度达到 0.908，或包含问题按 IDF 加权 42% 以上的内容词。
- `weak`：有命中，但没有一个片段达到上面任一条件。知识库多半没有这个问题的答案，命中只是主题相关；AI 应说明“没有找到直接相关的资料”，不要把这些命中当作答案引用。
- `none`：没有命中（包括重排门槛去掉了全部候选）。

判断依据是按最多 50 条组装的全部命中（截断到 `limit` 和重排之前，并入或列为重复的片段也算），所以同一个查询在不同 `limit` 下结果相同。两个数值在真实现场问题的标注集上选择，规则是有答案的问题判为 `weak` 不超过约 2%，在此前提下标出尽量多的无关问题；它是提示，不是正确性保证：有答案的问题也可能被判为 `weak`（英文提问的语义相似度偏低，更容易如此），无关问题也可能是 `strong`。`keyword=true` 和降级为全文检索时没有语义相似度，只按内容词覆盖判断。旧版服务的响应没有这个字段，应按未判断处理。

请求带 `drop_weak=true` 时，`match_quality` 为 `weak` 的检索不返回命中（`hits` 为空，`match_quality` 仍为 `weak`，查询日志记为零命中）；`strong` 和 `none` 不受影响。默认 `false`。CLI 对应 `--drop-weak`。

每条证据新增 `relative_score`：`relevance` 除以组装出的命中中最高的 `relevance`，取值 0–1，与 `limit` 无关。标识符分组可能让第一条命中的值小于 1。它只反映本次结果内部的相对差距，不能跨查询比较；`relevance` 本身是 RRF 排序量，有答案和无关问题的取值没有区分度。旧版服务的响应、`search` 和已保存的问答引用中没有这个字段（按 `null` 处理）。

`policy` 为 `chunk-rrf-v3`（默认）或 `chunk-keyword-v3`（`keyword=true`），启用重排时后接 `+rerank:…`。v3 相对 v2：响应带 `match_quality` 和 `relative_score`；默认检索在全文和向量两个列表之外加入短语列表（见下）；英文复合词的一词和两词写法在全文检索中互相匹配（`roll back` 与 `rollback`，默认和 `keyword=true` 都适用，规则见 docs/architecture.md ADR-005）。

短语列表：查询按符号切分（每个汉字、每个拉丁字母数字串各算一个符号，英文小写并做与全文索引相同的词形还原，忽略空白和标点），准入后的候选片段正文中与查询连续相同的最长符号串不少于 6 个时进入该列表，按最长串降序（再按已融合的得分）排列，同样按 RRF `1/(61+名次)` 计入。查询不足 6 个符号时没有这个列表；查询最多取前 128 个符号。它针对的是照抄报错原文或文档原句的提问：这类片段常因篇幅长、语义相似度排不进向量列表，只靠全文一个列表时会被两个列表都有的片段压过。

不同来源的内容相同（去掉 Markdown 标题行、空白、标点并忽略大小写后文本相同，或一段至少 64 个字符的文本包含在另一段中）或向量余弦相似度大于 0.97 时视为重复，只保留排名最高的一条，其余列在它的 `duplicates` 中（`source_id/chunk_id`，按排名）。没有重复时省略该字段。被合并或列为重复的分块不占用 `limit` 名额，也不计入每个来源最多 3 条的上限。合并与重复的判断按最多 50 条命中组装后再截断到 `limit`，排在 `limit` 之后的候选也会并入或列入前面的命中，所以较小 `limit` 的结果总是较大 `limit` 结果的前缀（重排扩大候选数时依赖这一点）。

`context` 操作按 `chunk_id`（证据中的 `chunk_id` 或相邻分块的 `chunk_id`）读取一个分块及其前后分块，`before`、`after` 默认 1，范围 0–10，裁剪规则与 `retrieve.context` 相同。`more_before`、`more_after` 表示更远处是否还有分块。分块不属于来源的当前版本（已被新修订替换或已删除）时返回 `not_found`，不会读到旧版本或跨版本的内容。

`retrieve` 在部分检索无法执行时降级而不是失败，并返回 `degraded=true` 和说明原因的 `degraded_reason`（正常时分别为 `false` 和 `null`；旧版服务的响应没有这两个字段，应按未降级处理）。原因以下列代码开头，多个原因用 `; ` 连接：

- `query_truncated`：查询超过向量模型 512 token 的窗口。向量检索只使用查询开头能放入窗口的部分，全文检索仍使用完整查询。AI 粘贴的日志、堆栈也能得到结果，但后半段内容只参与全文匹配；此时全文候选不受覆盖率准入的限制，只要命中任一内容词就参与排序。
- `model_unavailable`：本地向量模型缺失、校验失败或无法加载，本次只使用全文检索。
- `vector_index_unavailable`：向量索引无法打开或查询，本次只使用全文检索。
- `rerank_unavailable`：请求了重排（`rerank=true` 或全局设置开启），但重排模型缺失、校验失败或无法加载；结果保持融合排序。
- `rerank_failed`：重排模型推理出错；结果保持融合排序，与不重排时完全相同。

降级结果仍经过来源、修订和标识符校验，但缺少语义召回，可能漏掉只在含义上相关的资料；需要完整检索时先按原因修复模型或索引。`keyword=true` 本来就不使用向量，不会因此降级。`keyword=true` 只做全文检索：去掉疑问词和停用词后，片段（含标题）必须包含查询的全部内容词，标识符按整体词组匹配；查询只剩停用词时必须包含全部词。原有 `search` 不降级：超长查询仍返回 `invalid_input`，模型缺失时语义模式仍返回 `model_unavailable`。

`retrieve` 的 `indexing_pending` 统计尚未反映到检索结果的工作：导入任务、未同步的经验修改、未进入索引的已发布片段、排队或进行中的索引维护，以及按旧策略写入、等待后台重写的全文行和向量。`index_status` 分别给出 `index_rebuild_pending`（等待按当前分词与索引字段重写的全文行，词典更新未应用时另加 1）、`vector_rebuild_pending`（按旧前缀计算、等待重新向量化的已发布片段）和 `vector_rebuild_waiting_for_model`（上一轮后台处理没有可用模型，重新向量化暂停；模型安装后自动继续，暂停期间不算后台工作）。重写完成前，这些片段仍按原有全文行和向量参与检索。

`index_status` 的 `index_maintenance` 为 `idle/queued/running/failed`。`index_dirty_chunks` 大于 0 而状态为 `idle` 时，维护在等向量表连续 60 秒没有写入（最多等 10 分钟，累计 1024 个时不等，见 docs/server.md）；这些分块已经参与检索，维护只合并文件和更新索引，不改变结果。维护失败后按指数退避自动重试：首次 1 分钟后，每次失败加倍，最长 1 小时；等待重试期间不算后台工作，按需启动的后台进程可以空闲退出。`index_maintenance_error` 是最近一次维护错误，`index_maintenance_failures` 是连续失败次数，`index_maintenance_retry_at_ms` 是下次重试的 UTC 毫秒时间（未处于失败状态时为 `null`）。`optimize_index` 会立即排队重试。维护成功后错误和重试时间清空，失败次数归零。

`index_status.vector_index` 描述向量检索方式和 IVF 索引：`mode` 是查询当前的检索方式，`exact` 表示每次查询精确扫描全部向量，`ivf` 表示使用 IVF 索引；`index_min_rows` 是建 IVF 索引的行数（50 000，取值依据见 docs/architecture.md 的 ADR-006）。`rows_at_build`、`partitions`、`nprobes`、`last_build_ms`、`last_build_reason`（建索引的原因，取值同 `rebuild_pending`）和 `build_duration_ms` 来自最近一次建索引，`rows_now` 是当前已入索引的分块数，`sampled_recall_at_20` 和 `recall_checked_at_ms` 来自最近一次自检，`rebuild_pending` 是下次维护要重建索引的原因（`missing/unrecorded/growth/shrink/recall`），不需要时为 `null`。没有 IVF 索引时这些字段为 `null`，`mode` 为 `exact`。分块少于 50 000 个时不建 IVF 索引，查询结果与 `exact=true` 相同；旧版本或较大的表留下的向量索引在下次维护时删除。达到 50 000 个后，后台维护建索引，建好之前查询仍是精确扫描；按约 √行数 个分区（16–1024）训练，并在索引中记录目标分区大小（行数 ÷ 分区数）；Lance 优化索引时会合并小于目标四分之一、拆分大于目标四倍的分区，所以 `partitions` 是从索引读出的实际分区数。查询探测 1/8 的分区且至少 16 个（不超过分区数）。后台维护在行数增长到建索引时的 4 倍、删除后行数只需不到一半的分区，或自检召回不足时重建索引；行数回落到 50 000 以下时删除索引。自检在重建后、每天一次或行数变化超过十分之一时进行：随机抽取已入索引的分块，取其最内两级标题路径（没有标题路径时取来源标题），去重后最多 32 条，按查询前缀 `query: ` 向量化，比较这些类似提问的向量在近似检索与精确扫描下的前 20 条；召回率低于 0.95 即在下次维护重建，重建后仍不足时加倍探测分区数，直到达标或探测全部分区。不用分块自身的向量做查询：分块总落在自己的分区里，这样测出的召回高于真实提问。自检需要本地模型；模型已安装但未加载时维护等模型加载后再开始，没有模型时建索引但不自检。旧版本建立的索引没有这些记录，升级后首次维护按当前行数处理：不足 50 000 行时删除，达到时重建一次。

`document` 每次读取最多 64 KiB 正文，按实际返回的 `next_offset` 继续读取。无需把长文塞进经验条目的 1 MiB 正文限制。

检索的 `elapsed_ms` 包含本地查询向量化和检索处理，不包括请求排队、网络传输或问答生成。

文件导入的 `options` 字段：

```json
{
  "title": "",
  "project": "demo",
  "tags": ["运维"],
  "document_id": null,
  "if_revision": null
}
```

替换已有文件时必须同时提供 `document_id` 与最新 `if_revision`。导入返回持久化任务 ID；之后查询 `jobs`，只有 `ready` 才表示已发布。重复文件可能复用已有文档：内容（SHA-256）、项目、标题（显式指定时）和 tags 集合都相同时不新建文档，tags 比较前去掉首尾空白、去重并排序，顺序不同仍算同一文档。最终 `document_id` 以 ready 任务为准。重试只允许针对 `failed` 任务。文件名、原文件和校验值来自实际上传内容，不由模型生成。

RPC 不接受服务生命周期、任意服务器路径导入、原文件路径读取、问答内部准备/完成等内部操作。远程文件必须通过上传入口。

### 重排（可选）

`retrieve.rerank` 是可选布尔字段：`true` 用本机 cross-encoder 对融合排序后的候选重排，`false` 不重排，省略时按全局设置（默认关闭）。`keyword=true` 不使用模型，从不重排。重排时先把候选扩大到全局设置的候选数（默认 30，至少为 `limit`，最多 50），按（查询，标题 + 片段）逐条打分，丢弃低于无关门槛的候选，再按重排分数排序、截断到 `limit` 并重新编号 `citation`。门槛由评测程序 `examples/evaluate_retrieve.rs --rerank-calibrate` 只用标定集算出，规则见评测报告的 `method.rerank_calibration`。

响应新增两个字段：`rerank_applied` 只有模型确实给候选打了分、结果按其顺序返回时才为 `true`；否则为 `false`，`rerank_reason` 说明原因，以下列代码开头：`disabled`（请求或全局设置未开启）、`keyword`、`model_missing`（未安装重排模型）、`model_unavailable`（校验失败或无法加载）、`rerank_failed`、`no_candidates`（没有可重排的候选）。旧版服务的响应没有这两个字段，应按未重排处理。重排模型缺失或出错时检索照常返回融合排序的结果，不报错；若本次请求了重排，同时按上文标记 `degraded`。重排后的证据带 `rerank_score`（0–1，模型 logit 的 sigmoid，越大越相关），未重排时为 `null`；`relevance` 仍是融合排序的分值。重排后的 `policy` 在融合策略后追加 `+rerank:<模型>@<修订>:gate<门槛 logit>`，查询日志据此记录是否应用了重排。

重排模型不随 `init` 默认下载：`zhishu init --rerank-model` 下载固定修订的 BAAI/bge-reranker-base（MIT，约 1.1 GB），`zhishu init --offline-rerank-model DIR` 从目录导入；每个文件按 [重排模型清单](../assets/rerank-model-manifest.json) 校验 SHA-256，与向量模型同样严格。模型在首次重排时加载（两线程推理），300 秒未使用后释放。全局开关和候选数使用本机操作 `rerank_settings`（`update.enabled`、`update.candidates`，候选数 1–50；CLI：`zhishu rerank-settings --enable|--disable --candidates N`），保存在主库 `metadata` 表；远程 RPC 不接受这个操作。`status` 返回 `rerank` 对象：模型、修订、许可证、文件是否齐全、是否已加载、门槛和当前设置。

## 查询日志

知书进程每次成功执行 `search`、`retrieve` 或问答检索后，在数据目录的独立 SQLite 文件 `query-log.sqlite3`（表 `kb_query_log`）中写入一行，失败的请求和读取日志本身不记录。日志不写入主库 `knowledge.sqlite3`：主库每次提交都会让旧 `search` 的内存索引在下一次查询时整体重建。写入失败只输出诊断，不影响检索结果。日志不离开本机，默认开启、保留 90 天、最多 2 万条；新写入和后台启动时删除过期及超出上限的记录。

| 字段 | 含义 |
|---|---|
| `id`, `created_at_ms` | 递增编号、UTC 毫秒时间 |
| `command`, `mode` | `search`：`hybrid/semantic/keyword`；`retrieve`：`default/keyword/exact`，问答检索记为 `retrieve` + `ask` |
| `query`, `filter`, `kind`, `limit` | 请求原文与参数；`search` 只查经验，`kind` 为空 |
| `hits`, `hit_count` | 返回顺序的 `source_id/kind/revision/chunk_id/start/end`，即重排、门槛过滤和截断之后实际返回的结果；`search` 没有片段 ID，位置是摘要的字节范围 |
| `elapsed_ms`, `policy` | 与响应相同的耗时；`search` 记录 `e5-hybrid-exact-v3`，`retrieve` 记录响应中的策略，重排过的检索带 `+rerank:` 后缀 |
| `degraded`, `degraded_reason` | 与 `retrieve` 响应中的同名字段相同：是否因模型不可用、向量索引不可用或查询超过模型窗口而降级，以及原因（见上文 `retrieve` 的降级说明）；未降级时为 `false` 和 `null`。`search` 不降级，始终为 `false` |
| `index_stale` | 仅 `retrieve`：查询时有已提交的经验修改或已发布片段尚未进入统一索引，结果可能缺少当前内容；导入排队和索引维护不算。与 `degraded` 相互独立，用于解释零命中或缺少新内容的查询 |

`query_log` 按 `id` 倒序分页：`limit` 为 1–200，默认 50；`before` 传上一页返回的 `next_before`；`zero_hits=true` 只返回零命中查询；`command` 可选 `search` 或 `retrieve`。`total` 是符合筛选条件的总条数，`settings` 返回当前开关、保留天数和条数上限。

开关、保留天数（1–3650）、条数上限（1–1,000,000）和清空使用本机操作 `query_log_settings`（CLI：`zhishu query-log-settings`）。远程 RPC 不接受这个操作。开关和上限保存在主库 `metadata` 表，删除日志文件不会重新开启日志。日志文件在打开数据库时以 `CREATE TABLE IF NOT EXISTS` 方式创建，缺少的新列以 `ALTER TABLE ... ADD COLUMN` 补上；主库 schema 版本不变，旧程序可以继续打开同一数据目录。

## 问答流

```json
{
  "question": "问题内容",
  "conversation_id": null,
  "filter": { "project": null, "tags": [] },
  "kind": null
}
```

事件顺序为 `started`（会话/消息 ID）、`sources`（本次提供的证据）、若干 `delta`（文本增量），最后 `done` 或 `error`。无检索结果时没有 `sources`，也不调用问答模型。

问答按 `retrieve` 的 `context=1` 取证据，最多 6 条，按排名装入 `context_budget_bytes`：每条证据先装摘录及其后的相邻分块，放不下时截断，不跳过排名更高的证据；所有证据装完后，剩余预算再按排名给前面的相邻分块（从开头截断）。`sources` 中的证据带实际装入的 `context`，与模型读到的内容一致。

终结事件包含 `conversation_id/message_id/answer/citations/state/error`。没有收到终结事件时，不能认为回答完整；重新读取会话判断实际保存状态。状态包括 `generating/complete/failed/cancelled/interrupted`。服务重启后未完成生成标为 `interrupted`，不自动重放外部模型调用。运行中途结束的回答（客户端在回答开始前断开、内部错误等）标为 `failed`，不会一直停留在 `generating`，会话可以继续提问或删除。

模型配置中的 `context_budget_bytes` 控制输入字节预算，`max_output_tokens` 在问答和追问改写中均映射为兼容接口的 `max_completion_tokens`，`timeout_seconds` 控制单次模型请求超时。保存配置时，同源 API 的空密钥保留已有值；更换协议、域名或端口时必须提供新密钥或显式 `clear_api_key=true`，防止把旧密钥发给另一个服务。一次最多两路生成，同一个会话只允许一个正在生成的回答。
