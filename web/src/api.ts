export type Filter = { project?: string; tags: string[] };
export type Location = { page?: number; section?: string; start: number; end: number };
export type Evidence = {
  citation: number; chunk_id: number; source_id: string; kind: string; revision: number;
  title: string; project: string; tags: string[]; excerpt: string; location: Location;
  relevance: number; semantic_similarity?: number; score?: number; sources: string[];
};
export type Document = {
  id: string; title: string; project: string; tags: string[]; revision: number;
  filename: string; media_type: string; sha256: string; text_bytes: number; chunks: number;
  created_at_ms: number; updated_at_ms: number;
};
export type DocumentPage = { document: Document; body: string; offset: number; next_offset?: number; locations: Location[] };
export type Experience = {
  id: string; title: string; body: string; project: string; tags: string[]; applicability: string;
  sources: string[]; score?: number; score_reason: string; revision: number; created_at_ms: number; updated_at_ms: number;
};
export type ExperienceSummary = Pick<Experience, 'id' | 'title' | 'project' | 'tags' | 'score' | 'revision' | 'updated_at_ms'> & { excerpt: string };
export type Job = { id: string; document_id: string; filename: string; state: string; completed_chunks: number; total_chunks: number; error?: string; created_at_ms: number };
export type Conversation = { id: string; title: string; updated_at_ms: number };
export type Message = { id: string; role: string; body: string; state: string; citations: Evidence[]; error?: string };
export type Retrieval = { hits: Evidence[]; elapsed_ms: number; indexing_pending: number; policy: string };
export type IndexStatus = { documents: number; indexed_chunks: number; pending: number; failed_jobs: number; background_error?: string; index_dirty_chunks: number; index_maintenance: string };
export type ModelSettings = { base_url: string; model: string; has_api_key: boolean; context_budget_bytes: number; max_output_tokens: number; timeout_seconds: number };

export class ApiError extends Error {
  constructor(message: string, public status: number) { super(message); }
}

async function unpack(response: Response) {
  let value;
  try { value = await response.json(); } catch { throw new ApiError(`服务返回了无法解析的响应（${response.status}）`, response.status); }
  if (!response.ok || value.status === 'error') {
    if (response.status === 401) window.dispatchEvent(new Event('zhishu-unauthorized'));
    throw new ApiError(value.error?.message || `请求失败（${response.status}）`, response.status);
  }
  return value.data ?? value;
}

export async function rpc<T>(operation: Record<string, unknown>): Promise<T> {
  return unpack(await fetch('/api/v1/rpc', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ protocol_version: 1, request_id: crypto.randomUUID(), operation }),
  }));
}

export async function upload(file: File, options: Record<string, unknown>): Promise<Job> {
  const body = new FormData(); body.append('options', JSON.stringify(options)); body.append('file', file);
  return unpack(await fetch('/api/v1/imports', { method: 'POST', body }));
}

export async function ask(question: string, conversation_id: string | null, filter: Filter, onEvent: (name: string, value: any) => void, signal: AbortSignal) {
  const response = await fetch('/api/v1/ask', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question, conversation_id, filter, kind: null }), signal });
  if (!response.ok) { await unpack(response); return; }
  if (!response.body) throw new Error('浏览器未收到回答流');
  const reader = response.body.getReader(); const decoder = new TextDecoder();
  let buffer = ''; let terminal = false;
  try {
    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value, { stream: !done }).replace(/\r\n/g, '\n');
      let boundary;
      while ((boundary = buffer.indexOf('\n\n')) !== -1) {
        const event = buffer.slice(0, boundary); buffer = buffer.slice(boundary + 2);
        let name = ''; const data = [];
        for (const line of event.split('\n')) {
          if (line.startsWith('event:')) name = line.slice(6).trim();
          if (line.startsWith('data:')) data.push(line.slice(5).trimStart());
        }
        if (data.length) { onEvent(name, JSON.parse(data.join('\n'))); if (name === 'done' || name === 'error') terminal = true; }
      }
      if (done) break;
    }
    if (!terminal) throw new Error('连接已中断，回答未完成。请查看会话状态后再决定是否重试。');
  } finally { reader.releaseLock(); }
}

export const tags = (value: string) => [...new Set(value.split(/[,，]/).map(tag => tag.trim()).filter(Boolean))];
export const date = (value: number) => new Intl.DateTimeFormat('zh-CN', { month: 'short', day: 'numeric' }).format(value);
export const fullDate = (value: number) => new Date(value).toLocaleString('zh-CN');
export const size = (value: number) => value < 1024 ? `${value} B` : value < 1024 * 1024 ? `${(value / 1024).toFixed(1)} KB` : `${(value / 1024 / 1024).toFixed(1)} MB`;
export const errorText = (error: unknown) => error instanceof Error ? error.message : String(error);
