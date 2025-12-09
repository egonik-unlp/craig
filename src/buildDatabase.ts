import "dotenv/config";
import OpenAI from "openai";
import { writeFile } from "fs/promises";
import { MarkdownTextSplitter } from "@langchain/textsplitters";
import { readFile } from "fs/promises";
import { QdrantClient } from '@qdrant/js-client-rest';


async function loadBook(path: string) {
  const textFile = await readFile(path, { encoding: "utf8" });
  const splitter = new MarkdownTextSplitter({
    chunkSize: 300,
    chunkOverlap: 100,
  });
  const splat = await splitter.splitText(textFile);
  return splat
}
async function embedBook(data: string[], client: OpenAI): Promise<OpenAI.Embeddings.CreateEmbeddingResponse> {
  return await client.embeddings.create({ input: data, model: "text-embedding-3-small" })
}

export async function generateDataFromBooks() {
  const craig = "craig_general_information";
  const client = new QdrantClient({ url: 'http://127.0.0.1:6333' });
  const openai = new OpenAI();
  const splatted = await loadBook("datasets/chemistry2e/chemistry2e.md");
  const embeddings = await embedBook(splatted, openai);
  await writeFile("embedding_dump_c2e.json",
    embeddings.data.map((embedding) => JSON.stringify(embedding.embedding))
  );
  if (!(await client.collectionExists(craig)).exists) {
    await client.createCollection(craig, { vectors: { distance: "Cosine", size: 1536 } });
  }
  const points = splatted.flatMap((chunk, index) => {
    const embedding = embeddings.data[index]?.embedding;
    if (!embedding) {
      return [];
    }
    return {
      id: crypto.randomUUID(),
      vector: embedding,
      payload: {
        content: chunk,
        book: "OPENSTAX chemistry2e",
        chunk_index: index,
      },
    };
  });
  client.upsert(craig, { points: points });
}
