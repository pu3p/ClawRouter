import * as http from 'http';
import * as https from 'https';
import { IncomingMessage, ServerResponse } from 'http';
import { loadConfig } from './config';
import { resolveEmbeddingModel } from './embedding-models';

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

/** POST /v1/embeddings — OpenAI-compat, routes by model to Ollama or OpenRouter */
export async function handleV1Embeddings(req: IncomingMessage, res: ServerResponse): Promise<void> {
  const body = JSON.parse(await readBody(req));
  const model = resolveEmbeddingModel(body.model);

  if (model.backendType === 'ollama') {
    const input = Array.isArray(body.input) ? body.input : [body.input];
    const ollamaRes = await callOllamaEmbed(model.backendModel, input);
    jsonRes(res, 200, {
      object: 'list',
      model: model.id,
      data: ollamaRes.embeddings.map((emb: number[], i: number) => ({
        object: 'embedding', index: i, embedding: emb,
      })),
      usage: { prompt_tokens: ollamaRes.prompt_eval_count || 0, total_tokens: ollamaRes.prompt_eval_count || 0 },
    });
  } else {
    // Cloud model — pass through to OpenRouter
    await passthroughOpenRouter(req, res, body);
  }
}

/** POST /api/embed — Ollama native (current), proxy straight through */
export async function handleApiEmbed(req: IncomingMessage, res: ServerResponse): Promise<void> {
  await proxyToOllama(req, res, '/api/embed');
}

/** POST /api/embeddings — Ollama legacy, proxy straight through */
export async function handleApiEmbeddings(req: IncomingMessage, res: ServerResponse): Promise<void> {
  await proxyToOllama(req, res, '/api/embeddings');
}

/** Strip /v1 suffix from Ollama base URL for native API endpoints */
function ollamaOrigin(): string {
  return loadConfig().upstream.ollama.baseUrl.replace(/\/v1\/?$/, '').replace(/\/$/, '');
}

async function callOllamaEmbed(model: string, input: string[]): Promise<any> {
  const base = ollamaOrigin();
  const url = new URL(base + '/api/embed');

  return new Promise((resolve, reject) => {
    const r = http.request({
      hostname: url.hostname, port: url.port || 11434,
      path: url.pathname, method: 'POST',
      headers: { 'Content-Type': 'application/json' },
    }, (upstream) => {
      let data = '';
      upstream.on('data', (c: Buffer) => (data += c));
      upstream.on('end', () => {
        try { resolve(JSON.parse(data)); }
        catch (e) { reject(e); }
      });
    });
    r.on('error', reject);
    r.setTimeout(30000, () => { r.destroy(); reject(new Error('Ollama embed timeout')); });
    r.write(JSON.stringify({ model, input }));
    r.end();
  });
}

async function proxyToOllama(req: IncomingMessage, res: ServerResponse, path: string): Promise<void> {
  const base = ollamaOrigin();
  const url = new URL(base + path);

  return new Promise((resolve, reject) => {
    const proxyReq = http.request({
      hostname: url.hostname, port: url.port || 11434,
      path: url.pathname, method: req.method,
      headers: { 'Content-Type': 'application/json' },
    }, (upstream) => {
      res.writeHead(upstream.statusCode!, upstream.headers);
      upstream.pipe(res);
      upstream.on('end', resolve);
    });
    proxyReq.on('error', reject);
    req.pipe(proxyReq);
  });
}

async function passthroughOpenRouter(req: IncomingMessage, res: ServerResponse, body: any): Promise<void> {
  const cfg = loadConfig();
  const base = cfg.upstream.openrouter.baseUrl.replace(/\/$/, '');
  const url = new URL(base + '/embeddings');

  return new Promise((resolve, reject) => {
    const proxyReq = https.request({
      hostname: url.hostname, port: url.port || 443,
      path: url.pathname, method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${cfg.upstream.openrouter.apiKey}`,
        'HTTP-Referer': 'https://github.com/claw-proxy',
        'X-Title': 'claw-proxy',
        host: url.hostname,
      },
    }, (upstream) => {
      res.writeHead(upstream.statusCode!, upstream.headers);
      upstream.pipe(res);
      upstream.on('end', resolve);
    });
    proxyReq.on('error', reject);
    proxyReq.write(JSON.stringify(body));
    proxyReq.end();
  });
}
