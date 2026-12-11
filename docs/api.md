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

请求体解析还可能返回 413（过大）、415（媒体类型不支持）或 422（字段类型不符），同样返回 JSON 错误结构。

## 可远程调用的操作

原有 `add/get/update/rate/delete/search/list/status` 保留；`search` 的返回、筛选、评分排序和 `semantic` 兼容语义不变。新操作如下：

经验写入先提交权威 SQLite 记录，再同步统一检索索引。若索引同步失败，接口会报错，但正文可能已保存；应先按原 ID 获取最新修订并查看 `index_status`，不要换一个 ID 重复添加。未同步的新修订不会让旧内容冒充当前证据。

| command | 主要字段 | data |
|---|---|---|
| `retrieve` | `request.query/filter/kind/limit/keyword/exact` | `hits, elapsed_ms, indexing_pending, policy` |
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
| `index_status` | 无 | 文档/分块数、待处理工作、后台错误、索引维护状态 |
| `optimize_index` | 无 | `queued=true`；实际完成状态另查 |
| `query_log` | `request.before/limit/zero_hits/command`（均可省略） | `settings, total, entries, next_before`；只读 |

`retrieve.kind` 为 `document`、`experience` 或空；limit 为 1–50。每条证据含 `source_id/kind/revision/title/project/tags/excerpt/location`、排名值及可用时的向量相似度和人工评分。`location.start/end` 是标准化完整正文的 UTF-8 字节范围，PDF 另有 1 开始的 `page`，Markdown 可以附带 `section`。引用和排序分数不代表内容已验证。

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
| `elapsed_ms`, `policy` | 与响应相同的耗时；`search` 记录 `e5-hybrid-exact-v2`，`retrieve` 记录响应中的策略 |
| `degraded` | 仅 `retrieve`：有已提交的经验修改或已发布片段尚未进入统一索引，结果可能缺少当前内容；导入排队和索引维护不算降级 |

`query_log` 按 `id` 倒序分页：`limit` 为 1–200，默认 50；`before` 传上一页返回的 `next_before`；`zero_hits=true` 只返回零命中查询；`command` 可选 `search` 或 `retrieve`。`total` 是符合筛选条件的总条数，`settings` 返回当前开关、保留天数和条数上限。

开关、保留天数（1–3650）、条数上限（1–1,000,000）和清空使用本机操作 `query_log_settings`（CLI：`zhishu query-log-settings`）。远程 RPC 不接受这个操作。开关和上限保存在主库 `metadata` 表，删除日志文件不会重新开启日志。日志文件在打开数据库时以 `CREATE TABLE IF NOT EXISTS` 方式创建，主库 schema 版本不变，旧程序可以继续打开同一数据目录。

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

终结事件包含 `conversation_id/message_id/answer/citations/state/error`。没有收到终结事件时，不能认为回答完整；重新读取会话判断实际保存状态。状态包括 `generating/complete/failed/cancelled/interrupted`。服务重启后未完成生成标为 `interrupted`，不自动重放外部模型调用。

模型配置中的 `context_budget_bytes` 控制输入字节预算，`max_output_tokens` 在问答和追问改写中均映射为兼容接口的 `max_completion_tokens`，`timeout_seconds` 控制单次模型请求超时。保存配置时，同源 API 的空密钥保留已有值；更换协议、域名或端口时必须提供新密钥或显式 `clear_api_key=true`，防止把旧密钥发给另一个服务。一次最多两路生成，同一个会话只允许一个正在生成的回答。
