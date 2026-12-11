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

| command | 主要字段 | data |
|---|---|---|
| `retrieve` | `request.query/filter/kind/limit/keyword/exact` | `hits, elapsed_ms, indexing_pending, policy, degraded, degraded_reason` |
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
| `index_status` | 无 | 文档/分块数、待处理工作、全文与向量重建进度、后台错误、索引维护状态及维护失败信息 |
| `optimize_index` | 无 | `queued=true`；实际完成状态另查 |
| `query_log` | `request.before/limit/zero_hits/command`（均可省略） | `settings, total, entries, next_before`；只读 |

`retrieve.kind` 为 `document`、`experience` 或空；limit 为 1–50。每条证据含 `source_id/kind/revision/title/project/tags/excerpt/location`、排名值及可用时的向量相似度和人工评分。`location.start/end` 是标准化完整正文的 UTF-8 字节范围，PDF 另有 1 开始的 `page`，Markdown 可以附带 `section`。以下字段为新增的可选字段，旧版服务的响应和已保存的问答引用中没有，应按 `null` 处理：`applicability`（经验的适用条件，文档或为空时为 `null`）、`score_reason`（经验评分理由，同上）、`updated_at_ms`（经验当前修订或文档当前版本的更新时间，UTC 毫秒）、`section_path`（Markdown 片段从最外层到所在小节的标题列表，没有标题时为 `null`）。引用和排序分数不代表内容已验证。

`retrieve` 在部分检索无法执行时降级而不是失败，并返回 `degraded=true` 和说明原因的 `degraded_reason`（正常时分别为 `false` 和 `null`；旧版服务的响应没有这两个字段，应按未降级处理）。原因以下列代码开头，多个原因用 `; ` 连接：

- `query_truncated`：查询超过向量模型 512 token 的窗口。向量检索只使用查询开头能放入窗口的部分，全文检索仍使用完整查询。AI 粘贴的日志、堆栈也能得到结果，但后半段内容只参与全文匹配；此时全文候选不受覆盖率准入的限制，只要命中任一内容词就参与排序。
- `model_unavailable`：本地向量模型缺失、校验失败或无法加载，本次只使用全文检索。
- `vector_index_unavailable`：向量索引无法打开或查询，本次只使用全文检索。

降级结果仍经过来源、修订和标识符校验，但缺少语义召回，可能漏掉只在含义上相关的资料；需要完整检索时先按原因修复模型或索引。`keyword=true` 本来就不使用向量，不会因此降级。`keyword=true` 只做全文检索：去掉疑问词和停用词后，片段（含标题）必须包含查询的全部内容词，标识符按整体词组匹配；查询只剩停用词时必须包含全部词。原有 `search` 不降级：超长查询仍返回 `invalid_input`，模型缺失时语义模式仍返回 `model_unavailable`。

`retrieve` 的 `indexing_pending` 统计尚未反映到检索结果的工作：导入任务、未同步的经验修改、未进入索引的已发布片段、排队或进行中的索引维护，以及按旧策略写入、等待后台重写的全文行和向量。`index_status` 分别给出 `index_rebuild_pending`（等待按当前分词与索引字段重写的全文行，词典更新未应用时另加 1）、`vector_rebuild_pending`（按旧前缀计算、等待重新向量化的已发布片段）和 `vector_rebuild_waiting_for_model`（上一轮后台处理没有可用模型，重新向量化暂停；模型安装后自动继续，暂停期间不算后台工作）。重写完成前，这些片段仍按原有全文行和向量参与检索。

`index_status` 的 `index_maintenance` 为 `idle/queued/running/failed`。维护失败后按指数退避自动重试：首次 1 分钟后，每次失败加倍，最长 1 小时；等待重试期间不算后台工作，按需启动的后台进程可以空闲退出。`index_maintenance_error` 是最近一次维护错误，`index_maintenance_failures` 是连续失败次数，`index_maintenance_retry_at_ms` 是下次重试的 UTC 毫秒时间（未处于失败状态时为 `null`）。`optimize_index` 会立即排队重试。维护成功后错误和重试时间清空，失败次数归零。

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

替换已有文件时必须同时提供 `document_id` 与最新 `if_revision`。导入返回持久化任务 ID；之后查询 `jobs`，只有 `ready` 才表示已发布。重复文件可能复用已有文档，最终 `document_id` 以 ready 任务为准。重试只允许针对 `failed` 任务。文件名、原文件和校验值来自实际上传内容，不由模型生成。

RPC 不接受服务生命周期、任意服务器路径导入、原文件路径读取、问答内部准备/完成等内部操作。远程文件必须通过上传入口。

## 查询日志

知书进程每次成功执行 `search`、`retrieve` 或问答检索后，在数据目录的独立 SQLite 文件 `query-log.sqlite3`（表 `kb_query_log`）中写入一行，失败的请求和读取日志本身不记录。日志不写入主库 `knowledge.sqlite3`：主库每次提交都会让旧 `search` 的内存索引在下一次查询时整体重建。写入失败只输出诊断，不影响检索结果。日志不离开本机，默认开启、保留 90 天、最多 2 万条；新写入和后台启动时删除过期及超出上限的记录。

| 字段 | 含义 |
|---|---|
| `id`, `created_at_ms` | 递增编号、UTC 毫秒时间 |
| `command`, `mode` | `search`：`hybrid/semantic/keyword`；`retrieve`：`default/keyword/exact`，问答检索记为 `retrieve` + `ask` |
| `query`, `filter`, `kind`, `limit` | 请求原文与参数；`search` 只查经验，`kind` 为空 |
| `hits`, `hit_count` | 返回顺序的 `source_id/kind/revision/chunk_id/start/end`；`search` 没有片段 ID，位置是摘要的字节范围 |
| `elapsed_ms`, `policy` | 与响应相同的耗时；`search` 记录 `e5-hybrid-exact-v3`，`retrieve` 记录响应中的策略 |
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

终结事件包含 `conversation_id/message_id/answer/citations/state/error`。没有收到终结事件时，不能认为回答完整；重新读取会话判断实际保存状态。状态包括 `generating/complete/failed/cancelled/interrupted`。服务重启后未完成生成标为 `interrupted`，不自动重放外部模型调用。运行中途结束的回答（客户端在回答开始前断开、内部错误等）标为 `failed`，不会一直停留在 `generating`，会话可以继续提问或删除。

模型配置中的 `context_budget_bytes` 控制输入字节预算，`max_output_tokens` 在问答和追问改写中均映射为兼容接口的 `max_completion_tokens`，`timeout_seconds` 控制单次模型请求超时。保存配置时，同源 API 的空密钥保留已有值；更换协议、域名或端口时必须提供新密钥或显式 `clear_api_key=true`，防止把旧密钥发给另一个服务。一次最多两路生成，同一个会话只允许一个正在生成的回答。
