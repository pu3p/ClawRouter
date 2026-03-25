import { loadConfig } from './config';

export type EmbeddingModelDef = {
  id: string;
  aliases: string[];
  backendType: 'ollama' | 'openai';
  backendModel: string;
  dimensions: number;
};

const EMBEDDING_MODELS: EmbeddingModelDef[] = [
  {
    id: 'ollama/qwen3-embedding:4b',
    aliases: ['qwen3-embedding', 'qwen3-embedding:4b', 'local'],
    backendType: 'ollama',
    backendModel: 'qwen3-embedding:4b',
    dimensions: 2560,
  },
  {
    id: 'openai/text-embedding-3-small',
    aliases: ['text-embedding-3-small', 'embed-small'],
    backendType: 'openai',
    backendModel: 'text-embedding-3-small',
    dimensions: 1536,
  },
  {
    id: 'openai/text-embedding-3-large',
    aliases: ['text-embedding-3-large', 'embed-large'],
    backendType: 'openai',
    backendModel: 'text-embedding-3-large',
    dimensions: 3072,
  },
];

export function resolveEmbeddingModel(model?: string): EmbeddingModelDef {
  const name = model || loadConfig().defaultEmbedModel;
  const found = EMBEDDING_MODELS.find(
    m => m.id === name || m.backendModel === name || m.aliases.includes(name)
  );
  if (found) return found;
  // Unknown model — assume Ollama local
  return {
    id: `ollama/${name}`,
    aliases: [],
    backendType: 'ollama',
    backendModel: name,
    dimensions: 0,
  };
}
