# 知书服务器与网页

知书的服务器版本同时提供网页、远程 CLI 和原有本机 IPC。SQLite、LanceDB 与本地向量模型都在知书进程内运行，不需要独立数据库或 Node 服务。模型文件和知识数据仍放在数据目录中。

## 构建与启动

在仓库根目录执行。需要 Rust 1.92+、Bun、C/C++ 编译工具和 `protoc`；`protoc` 用于编译 Lance 依赖，不修改项目的协议文件。

```sh
cargo xtask build-server

# 初始化检索模型；也可以用已有模型目录执行 init --offline-model。
./target/release/zhishu --data-dir .local/knowledge init
# init 启动的是按需后台；切换为常驻网页服务前先停止它。
./target/release/zhishu --data-dir .local/knowledge daemon stop
./target/release/zhishu --data-dir .local/knowledge serve
```

构建入口先通过 Bun 构建网页，再编译服务二进制；默认使用两路编译任务，保留仓库的 release / ThinLTO 配置。首次构建包含大型查询引擎依赖，耗时较长；开发时可使用 `cargo xtask build-server --debug`。Bun 和 protoc 支持项目内 `.local/tooling/` 中已有工具，也保留已有 PATH / `PROTOC` 配置。

打开 `http://127.0.0.1:7331`。启动信息给出访问令牌文件的位置，默认是数据目录内的 `access-token`；读取其内容登录网页。首次启动自动创建随机令牌，程序不会把令牌写入日志。网页使用会话 Cookie，远程 CLI 使用 Bearer 令牌。

远程监听必须配置有效的 TLS 证书和私钥。将下面的路径替换成服务器上实际存在的文件：

```sh
./target/release/zhishu --data-dir /绝对路径/knowledge serve \
  --bind 0.0.0.0:7331 \
  --tls-cert /绝对路径/fullchain.pem \
  --tls-key /绝对路径/privkey.pem
```

证书必须被客户端信任，且与访问主机名匹配。`/health` 返回 `status=ok` 表示 HTTP 服务已运行；模型、索引和任务状态在登录后的设置及导入任务中查看。Ctrl+C 正常停止服务；同一数据目录只允许一个后台拥有写入权。

### 反向代理

也可以只在本机监听 HTTP，由外部 nginx、Caddy 等反向代理终止 TLS。这时浏览器的来源是 `https://域名`，而知书收到的是本机 HTTP 请求；需要加 `--trusted-proxy`，否则登录和所有写请求都会因来源校验失败返回 403：

```sh
./target/release/zhishu --data-dir /绝对路径/knowledge serve --bind 127.0.0.1:7331 --trusted-proxy
```

开启后，知书按代理传来的 `X-Forwarded-Proto` 和 `X-Forwarded-Host`（缺省时用 `Host`）校验 `Origin`；协议为 `https` 时会话 Cookie 带 `Secure`；登录限速按 `X-Forwarded-For` 最右侧一项，即代理自己追加的客户端地址计数。默认不开启，此时忽略这些头，行为与以前相同。

只有所有请求都经过这个代理时才能开启：服务应只监听本机或内网地址，代理必须覆盖（而不是透传）客户端发来的 `X-Forwarded-Proto` 和 `X-Forwarded-Host`，并向 `X-Forwarded-For` 追加真实客户端地址。nginx 示例：

```nginx
location / {
    proxy_pass http://127.0.0.1:7331;
    proxy_set_header Host $http_host;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_set_header X-Forwarded-Host $http_host;  # 含非默认端口，须与浏览器的 Origin 一致
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_buffering off;  # 问答使用 SSE 流式返回
}
```

## 日常使用

- **资料**：上传 Markdown、UTF-8 TXT 或文本型 PDF；批量上传逐个提交。单文件最多 50 MiB，提取的正文最多 20 MiB。加密 PDF、扫描件和非 UTF-8 文本会明确报错。
- **导入**：返回任务 ID后可查看进度；`ready` 表示正文和向量均已发布。失败任务保留错误，修正环境后可以重试。完全相同的文件、项目与标签复用现有文档。
- **更新**：通过“更新文件”提交新修订；新修订就绪前继续使用旧版。并发更新以修订号保护，冲突后重新读取再判断。
- **检索**：新统一检索在文档与经验的片段上分别进行全文和向量召回，使用 RRF 融合排序。关键词模式不加载向量模型。相关性、人工评分都不代表事实正确率。
- **问答**：在设置中填写模型 API 基础地址（例如包含 `/v1` 的地址）、模型名称及密钥。服务调用该地址下的 `/chat/completions`，使用 `max_completion_tokens` 限制输出；所配置的提供方须支持这一请求参数和流式协议。密钥不会通过设置查询返回。
- **追问**：使用同一个模型服务将历史指代改写为独立检索问题，再检索原文作答。历史回答本身不作为新的知识来源。
- **出处**：回答保留使用时的原文片段、来源 ID、修订号和位置。资料更新后明确区分旧引用与当前原文；删除资料后，已有会话中的引用快照仍保留。
- **查询日志**：每次成功的检索在数据目录的 `query-log.sqlite3` 中记录查询原文、筛选条件、命中来源、耗时和是否降级，用于查找零命中、降级和慢查询。默认开启、保留 90 天、最多 2 万条，只在本机保存；网页和远程 CLI 只能读取，开关和清空用服务主机上的 `zhishu query-log-settings`。详见 [查询日志](api.md#查询日志)。

只有问答及追问解析会把问题、必要历史和选中片段发送给配置的模型服务。上传、分块、向量化和检索在知识库服务器完成。输入预算按 UTF-8 字节控制，不是模型 token 数；提供方的上下文限制仍以其接口为准。证据按检索排名依次装入，最多 6 条：放不下的一条在 UTF-8 字符边界截断并标注“摘录已截断”，剩余预算不足以放下有意义的摘录时停止，不会跳过高排名证据去装低排名证据。历史对话从最近一轮开始按时间连续装入，一轮放不下就停止，不会跳过近期对话改用更早的对话。

回答没有检索依据时不会请求模型。生成中断、取消、模型错误和无效引用均有独立状态，不显示为完整成功。引用检查只检查编号是否来自已提供的片段，不能自动证明结论正确。代码块（``` 或 ~~~）和行内代码中的 `[n]`（例如 `arr[0]`）不算引用；代码之外的 `[n]` 都按引用处理，编号超出本次提供的片段范围时判为无效引用。网页按同一规则把引用渲染为出处链接。

## 远程 CLI

客户端和服务端使用同版本、带 `server` 功能的 `zhishu`。令牌文件由你从服务器安全复制到客户端，限制其他用户读取。

```sh
zhishu --server https://你的服务器:7331 --token-file /本机/令牌文件 retrieve '需要查找的问题'
# 每条证据附带前后各 1 个相邻分块；再按证据中的 chunk_id 向前后多读几个分块。
zhishu --server https://你的服务器:7331 --token-file /本机/令牌文件 retrieve '需要查找的问题' --context 1
zhishu --server https://你的服务器:7331 --token-file /本机/令牌文件 context 1234 --before 3 --after 3
zhishu --server https://你的服务器:7331 --token-file /本机/令牌文件 import ./操作说明.md --project demo --tag 运维
zhishu --server https://你的服务器:7331 --token-file /本机/令牌文件 jobs
zhishu --server https://你的服务器:7331 --token-file /本机/令牌文件 ask '这些资料中，部署的前置条件有哪些？'
```

也可设置 `ZHISHU_SERVER`、`ZHISHU_TOKEN`。远程模式不接受 `--data-dir`，连接失败不会回退到本地知识库。`serve`、`init`、`daemon` 和安装命令只能在服务主机本地执行。

CLI 继续使用单个 JSON 输出及原有退出码。`ask` 等待流式生成结束后输出完整结果，运行错误返回非零退出码；会话及已收到的部分答案可以从网页查看。经验索引同步失败或请求中断时，正文可能已经提交，应先按原 ID 查询最新修订及索引状态，不要盲目重复提交。

原有 `search` 只查询经验并保留旧排序和返回结构。新的 AI 调用应使用 `retrieve`，再按来源类型读取 `get` 或 `document`；`--exact` 绕过向量索引用于精确检索对照，不等于事实验证。证据的 `excerpt` 只含命中分块；答案常在相邻分块时用 `--context 1`（最多 2），或用 `context` 按 `chunk_id` 读取同一版本的前后分块，规则见 [API 说明](api.md)。不同来源的重复内容只保留排名最高的一条，其余列在 `duplicates`。

## 资源、恢复与升级

默认单任务导入、每批 4 个分块、本地推理 2 线程；向量索引缓存 64 MiB、元数据缓存 32 MiB。程序设置 Lance 计算线程默认 2、可溢写计算池默认 256 MiB；这些是组件预算，不是整个进程 RSS 的硬上限。查询与索引维护可以并行，索引维护期间暂停新的后台导入批次。

分块少于 50 000 个时不建向量索引，每次查询精确扫描全部向量（依据见 docs/architecture.md 的 ADR-006）；达到后建立 IVF_FLAT，不量化原始向量。未进入 ANN 索引的新片段仍参与查询；后台定期合并文件和更新索引。`index-status` 的 `vector_index.mode` 说明当前是 `exact` 还是 `ivf`。手动 `optimize-index` 返回 `queued=true` 表示维护请求已提交，完成状态查看 `index-status` 的 `index_maintenance`，不能把提交成功当作维护完成。

无后台工作时每秒检查一次任务，交互请求仍即时入队。常驻服务每天维护派生索引；累计 1024 个待处理分块（例如批量重建期间）或重建结束时也会维护：合并写入产生的小数据片段，再删除被替换超过 5 分钟的向量表旧版本及只被它们引用的文件。正在进行的查询读取它开始时的版本，替换不足 5 分钟的版本不删除，所以不会中断查询；维护结束后仍有这样的旧版本时，等最新版本满 5 分钟再清理一次。服务启动时也清理一次。删除首先影响查询可见性，不承诺磁盘内容立即擦除。

SQLite 保存原文、分块原始向量、版本和任务；LanceDB 是可重建的派生索引。丢失索引表后，程序从 SQLite 分批恢复，恢复中检索范围可能尚不完整，`indexing_pending` 会指出待处理工作。向量索引损坏或无法打开时，`retrieve` 退回全文检索并以 `degraded=true` 和 `degraded_reason` 标明，不会当作没有相关资料；其他索引错误仍明确返回。导入任务失败后，已写入索引但未发布的分块会被后台清理；重试任务时重新建立这些分块的索引。

首次升级已有经验库时，自动在 `backups/` 创建一致性的升级前 SQLite 快照，再迁移到 schema 3。保留原 ID、评分、修订号和向量；已有经验后台回填到统一索引。完成情况查看 `index-status`。

从阶段 2 之前的版本升级（分词策略 3、向量策略 2）时，数据目录和令牌不变，不需要重新 `init`：

- 首次启动先用 `VACUUM INTO` 在 `backups/` 生成主库快照 `before-index-v3-<毫秒>.sqlite3`，再按新分词重写经验的旧全文索引，并为统一索引加上适用条件与标题路径列。
- 统一索引的全文行和向量在后台分批重建：全文按当前分词与索引字段重写；向量按新的前缀（标题路径、适用条件、标签）重新计算，前缀没变的片段沿用原向量。重建完成前 `indexing_pending` 大于 0，`index-status` 分别给出 `index_rebuild_pending` 和 `vector_rebuild_pending`；尚未重建的片段按原有全文行和向量继续参与检索。
- 重新向量化需要本地模型。没有模型时 `vector_rebuild_waiting_for_model` 为 `true`，向量重建暂停且不算后台工作，装好模型后自动继续。
- 向量索引：已有 `vectors` 目录但没有建索引记录的库，首次启动排队一次索引维护。分块少于 50 000 个时删除旧程序建的 IVF 索引，此后精确扫描全部向量（`vector_index.mode` 为 `exact`），结果与 `--exact` 相同；达到 50 000 个时按 `unrecorded` 重建一次 IVF 索引，按约 √片段数 个分区并在索引里记录目标分区大小，之后按记录维护。没有建索引记录时查询就已绕过旧索引，不必等维护完成。重建在后台完成，提交前查询继续精确扫描；结果见 `index-status` 的 `vector_index`（`mode`、`last_build_reason`、`partitions`、`nprobes`、`sampled_recall_at_20`、`rebuild_pending`）。重建后查询只探测约 1/8 的分区，召回由自检保证不低于 0.95；自检用标题路径或来源标题按查询前缀向量化后的类似提问的向量，需要本地模型。
- 重排默认关闭，升级不会下载重排模型；需要时按 README 的“可选：本地重排模型”另行安装，规则见 [API 说明](api.md) 的“重排（可选）”。
- 回退到阶段 2 之前的程序时，恢复升级前停服备份的整个数据目录。升级后的全文行和向量已按新策略重写，旧程序不会把它们改回去；只用 `before-index-v3` 快照替换主库不能还原 LanceDB 中的派生索引，也会丢失升级后的写入。

完整备份应先停止服务，再备份整个数据目录。运行数据放在本机磁盘，不使用网络共享目录。回退旧程序时恢复升级前快照；旧程序不能读取新文档与会话，快照也不包含升级后的写入，回退前应另存当前完整数据。

“数万篇长文、2 核 4 GB、两路并发 P95≤2 秒”是待真实资料验收的目标。验证必须同时记录硬件、文档数量、实际分块数、峰值内存与导入/索引时间；少量资料运行成功不能证明达到容量目标。
