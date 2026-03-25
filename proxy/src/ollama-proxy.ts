import * as http from 'http';
import * as https from 'https';
import { IncomingMessage, ServerResponse } from 'http';
import { loadConfig, Config } from './config';

function readBody(req: IncomingMessage): Promise<string> {
  return new Promise((resolve, reject) => {
    let data = '';
    req.on('data', (c: Buffer) => (data += c));
    req.on('end', () => resolve(data));
    req.on('error', reject);
  });
}

function jsonRes(res: ServerResponse, status: number, body: any) {
  res.writeHead(status, { 'Content-Type': 'application/json' });
  res.end(JSON.stringify(body));
}

function shouldFallback(err: any): boolean {
  if (!err.statusCode) return true; // network error / timeout
  const code = err.statusCode;
  return code === 429 || code >= 500;
}

// ── Inference: /api/generate, /api/chat ──────────────────────────────

export async function proxyOllamaInference(
  req: IncomingMessage, res: ServerResponse, endpoint: string
): Promise<void> {
  const cfg = loadConfig();
  const body = await readBody(req);
  const parsed = JSON.parse(body);

  // Cloud routing: if model isn't local and cloud routing is enabled, translate to OpenRouter
  if (cfg.upstream.ollama.allowCloudRouting && isCloudModel(parsed.model)) {
    return routeToCloud(parsed, endpoint, res, cfg);
  }

  // Try Ollama, then fallbacks
  try {
    await pipeToOllama(cfg, endpoint, body, res);
  } catch (err: any) {
    if (!shouldFallback(err) || cfg.upstream.ollama.chatFallbacks.length === 0) throw err;
    console.log(`[ollama-proxy] Ollama failed (${err.message}), trying fallbacks`);
    await tryFallbacks(parsed, endpoint, res, cfg);
  }
}

function isCloudModel(model: string): boolean {
  // Models with a provider prefix (e.g. "anthropic/claude-sonnet-4.6") or known cloud names
  return model?.includes('/') && !model.startsWith('ollama/');
}

/** Strip /v1 suffix from Ollama base URL for native API endpoints */
function ollamaOrigin(cfg: Config): string {
  return cfg.upstream.ollama.baseUrl.replace(/\/v1\/?$/, '').replace(/\/$/, '');
}

async function pipeToOllama(
  cfg: Config, path: string, body: string, res: ServerResponse
): Promise<void> {
  const base = ollamaOrigin(cfg);
  const url = new URL(base + path);

  return new Promise((resolve, reject) => {
    const proxyReq = http.request({
      hostname: url.hostname, port: url.port || 11434,
      path: url.pathname, method: 'POST',
      headers: { 'Content-Type': 'application/json' },
    }, (upstream) => {
      if (upstream.statusCode! >= 400) {
        let data = '';
        upstream.on('data', (c: Buffer) => (data += c));
        upstream.on('end', () => {
          const err: any = new Error(`Ollama ${upstream.statusCode}: ${data}`);
          err.statusCode = upstream.statusCode;
          reject(err);
        });
        return;
      }
      res.writeHead(upstream.statusCode!, upstream.headers);
      upstream.pipe(res);
      upstream.on('end', resolve);
    });
    proxyReq.on('error', reject);
    proxyReq.setTimeout(10000, () => { proxyReq.destroy(); reject(new Error('Ollama timeout')); });
    proxyReq.write(body);
    proxyReq.end();
  });
}

async function tryFallbacks(
  parsed: any, endpoint: string, res: ServerResponse, cfg: Config
): Promise<void> {
  const openaiBody = ollamaToOpenAI(parsed, endpoint);
  let lastErr: Error | null = null;

  for (const model of cfg.upstream.ollama.chatFallbacks) {
    try {
      openaiBody.model = model;
      const upstream = await callOpenRouter(cfg, openaiBody, parsed.stream !== false);
      if (parsed.stream !== false) {
        res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache' });
        upstream.pipe(res);
        await new Promise<void>((r) => upstream.on('end', r));
      } else {
        const data = await collectBody(upstream);
        const result = JSON.parse(data);
        jsonRes(res, 200, openAIToOllama(result, endpoint, parsed.model));
      }
      return;
    } catch (e: any) {
      lastErr = e;
      continue;
    }
  }
  throw lastErr || new Error('All fallbacks failed');
}

async function routeToCloud(
  parsed: any, endpoint: string, res: ServerResponse, cfg: Config
): Promise<void> {
  const openaiBody = ollamaToOpenAI(parsed, endpoint);
  openaiBody.model = parsed.model;
  const stream = parsed.stream !== false;
  const upstream = await callOpenRouter(cfg, openaiBody, stream);

  if (stream) {
    res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache' });
    upstream.pipe(res);
  } else {
    const data = await collectBody(upstream);
    const result = JSON.parse(data);
    jsonRes(res, 200, openAIToOllama(result, endpoint, parsed.model));
  }
}

// ── Format translation ───────────────────────────────────────────────

function ollamaToOpenAI(body: any, endpoint: string): any {
  if (endpoint === '/api/chat') {
    return {
      model: body.model,
      messages: body.messages,
      stream: body.stream !== false,
      ...(body.tools && { tools: body.tools }),
      ...(body.options?.temperature !== undefined && { temperature: body.options.temperature }),
      ...(body.options?.num_predict !== undefined && { max_tokens: body.options.num_predict }),
    };
  }
  // /api/generate
  const messages: any[] = [];
  if (body.system) messages.push({ role: 'system', content: body.system });
  messages.push({ role: 'user', content: body.prompt });
  return {
    model: body.model,
    messages,
    stream: body.stream !== false,
    ...(body.options?.temperature !== undefined && { temperature: body.options.temperature }),
    ...(body.options?.num_predict !== undefined && { max_tokens: body.options.num_predict }),
  };
}

function openAIToOllama(result: any, endpoint: string, model: string): any {
  const content = result.choices?.[0]?.message?.content || '';
  if (endpoint === '/api/chat') {
    return {
      model,
      message: { role: 'assistant', content },
      done: true,
      done_reason: 'stop',
      ...(result.usage && {
        prompt_eval_count: result.usage.prompt_tokens,
        eval_count: result.usage.completion_tokens,
      }),
    };
  }
  // /api/generate
  return {
    model,
    response: content,
    done: true,
    ...(result.usage && {
      prompt_eval_count: result.usage.prompt_tokens,
      eval_count: result.usage.completion_tokens,
    }),
  };
}

// ── Admin passthrough ────────────────────────────────────────────────

const HOP_HEADERS = new Set([
  'connection', 'keep-alive', 'proxy-authenticate', 'proxy-authorization',
  'te', 'trailers', 'transfer-encoding', 'upgrade',
]);

export async function proxyOllamaAdmin(
  req: IncomingMessage, res: ServerResponse
): Promise<void> {
  const cfg = loadConfig();
  const base = ollamaOrigin(cfg);
  const url = new URL(base + req.url);

  const fwdHeaders: Record<string, string> = {};
  for (const [k, v] of Object.entries(req.headers)) {
    if (!HOP_HEADERS.has(k.toLowerCase()) && k.toLowerCase() !== 'host' && v) {
      fwdHeaders[k] = Array.isArray(v) ? v.join(', ') : v;
    }
  }

  return new Promise((resolve, reject) => {
    const proxyReq = http.request({
      hostname: url.hostname, port: url.port || 11434,
      path: url.pathname + url.search, method: req.method,
      headers: fwdHeaders,
    }, (upstream) => {
      res.writeHead(upstream.statusCode!, upstream.headers);
      upstream.pipe(res);
      upstream.on('end', resolve);
    });
    proxyReq.on('error', reject);
    req.pipe(proxyReq);
  });
}

// ── Model list merge ─────────────────────────────────────────────────

export async function buildOllamaModelList(): Promise<any[]> {
  const cfg = loadConfig();
  if (!cfg.upstream.ollama.enabled) return [];
  const base = ollamaOrigin(cfg);
  const url = new URL(base + '/api/tags');

  return new Promise((resolve) => {
    const r = http.request({
      hostname: url.hostname, port: url.port || 11434,
      path: url.pathname, method: 'GET',
    }, (upstream) => {
      let data = '';
      upstream.on('data', (c: Buffer) => (data += c));
      upstream.on('end', () => {
        try {
          const { models } = JSON.parse(data);
          resolve((models || []).map((m: any) => ({
            id: `ollama/${m.name}`,
            object: 'model',
            created: new Date(m.modified_at || 0).getTime(),
            owned_by: 'ollama',
          })));
        } catch { resolve([]); }
      });
    });
    r.on('error', () => resolve([]));
    r.setTimeout(2000, () => { r.destroy(); resolve([]); });
    r.end();
  });
}

// ── Helpers ──────────────────────────────────────────────────────────

function callOpenRouter(cfg: Config, body: any, stream: boolean): Promise<NodeJS.ReadableStream> {
  const base = cfg.upstream.openrouter.baseUrl.replace(/\/$/, '');
  const url = new URL(base + '/chat/completions');

  return new Promise((resolve, reject) => {
    const r = https.request({
      hostname: url.hostname, port: url.port || 443,
      path: url.pathname, method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${cfg.upstream.openrouter.apiKey}`,
        'HTTP-Referer': 'https://github.com/claw-proxy',
        'X-Title': 'claw-proxy',
      },
    }, (upstream) => {
      if (upstream.statusCode! >= 400) {
        let data = '';
        upstream.on('data', (c: Buffer) => (data += c));
        upstream.on('end', () => reject(new Error(`OpenRouter ${upstream.statusCode}: ${data}`)));
        return;
      }
      resolve(upstream);
    });
    r.on('error', reject);
    r.setTimeout(120000, () => { r.destroy(); reject(new Error('OpenRouter timeout')); });
    r.write(JSON.stringify(body));
    r.end();
  });
}

function collectBody(stream: NodeJS.ReadableStream): Promise<string> {
  return new Promise((resolve, reject) => {
    let data = '';
    stream.on('data', (c: Buffer) => (data += c));
    stream.on('end', () => resolve(data));
    stream.on('error', reject);
  });
}
