import "dotenv/config";
import OpenAI from "openai";
import * as fs from "fs/promises";
import { MarkdownTextSplitter } from "@langchain/textsplitters";
import { QdrantClient } from '@qdrant/js-client-rest';
import { configDotenv } from "dotenv";
import { readFileSync } from "fs";
import { readFile } from 'fs/promises'; // Use the promise version of fs
import { parse } from 'csv-parse/sync'; // Use the sync version for cleaner logic
import type { Schemas } from "@qdrant/js-client-rest";
configDotenv();

type PointStruct = Schemas["PointStruct"];

export interface QANode {
  chunk: string,
  Reasoning_type: string,
  Question: string,
  Answer: string,
  Context: string
}


async function getCsvData(csvFilePath: string): Promise<QANode[]> {
  try {
    // 1. Await the file read operation directly
    const fileContent = await readFile(csvFilePath, { encoding: 'utf8' });
    // 2. Parse the content synchronously (since we already awaited the file load)
    const records = parse(fileContent, {
      columns: true,
      skip_empty_lines: true,
    });
    // 3. Now we can actually return the data
    return records as QANode[];
  } catch (err) {
    console.error("Error processing CSV:", err);
    throw err; // or return [] depending on your error handling needs
  }
}

async function loadQADataset() {
  const csvFilePath = 'datasets/ChemLit-QA/ChemLit-QA-Main/chemlit_qa_full_dataset_1025_entries.csv'; // Assuming a data.csv file exists
  const data = await getCsvData(csvFilePath);
  const dataStringArray = data.map((node) => JSON.stringify(node));
  // Filter out any empty strings just in case
  return dataStringArray.filter(chunk => chunk.trim().length > 0);
}

async function loadQADatasetPayloads() {
  const csvFilePath = 'datasets/ChemLit-QA/ChemLit-QA-Main/chemlit_qa_full_dataset_1025_entries.csv'; // Assuming a data.csv file exists
  const data = await getCsvData(csvFilePath);
  return data;
}

async function loadBook(path: string) {
  const textFile = await fs.readFile(path, { encoding: "utf8" });

  // Note: 300 chars is quite small for RAG (~50 words). 
  // You might get better semantic results increasing this to 1000-1500 later.
  const splitter = new MarkdownTextSplitter({
    chunkSize: 300,
    chunkOverlap: 100,
  });

  // Filter out any empty strings just in case
  const splat = await splitter.splitText(textFile);
  return splat.filter(chunk => chunk.trim().length > 0);
}

// Helper to process in batches
async function getBatchedEmbeddings(
  data: string[],
  client: OpenAI,
  batchSize = 100
): Promise<OpenAI.Embeddings.Embedding[]> {
  const allEmbeddings: OpenAI.Embeddings.Embedding[] = [];

  console.log(`Starting embedding for ${data.length} chunks...`);

  for (let i = 0; i < data.length; i += batchSize) {
    const batch = data.slice(i, i + batchSize);
    console.log(`Processing batch ${i / batchSize + 1} (${batch.length} items)`);
    try {
      const response = await client.embeddings.create({
        input: batch,
        model: "text-embedding-3-small",
      });
      allEmbeddings.push(...response.data);
    } catch (e) {
      console.error(`Error processing batch starting at index ${i}:`, e);
      throw e;
    }
  }
  return allEmbeddings;
}

export async function generateDataFromBooks() {
  const craig = "craig_general_information";
  const client = new QdrantClient({ url: 'http://127.0.0.1:6333' });
  const openai = new OpenAI();

  // 1. Load and Split
  const splatted = await loadBook("datasets/chemistry2e/chemistry2e_full.md");

  // 2. Get Embeddings (Batched)
  // We get just the embedding objects array back
  // const embeddingObjects = await getBatchedEmbeddings(splatted, openai);

  // 3. Save Dump (Optional)
  // await writeFile("embedding_dump_c2e.json",
  //   JSON.stringify(embeddingObjects.map(e => e.embedding))
  // );
  const fileText = readFileSync("./embedding_dump_c2e.json", { encoding: "utf8" });
  const embeddingObjects = JSON.parse(fileText);
  // 4. Prepare Qdrant Collection
  const collectionExists = await client.collectionExists(craig);
  if (!collectionExists.exists) {
    await client.createCollection(craig, { vectors: { distance: "Cosine", size: 1536 } });
  }

  // 5. Map to Qdrant Points
  const points = splatted.map((chunk, index) => {
    // We match by index because the arrays are aligned
    const embedding = embeddingObjects[index];

    if (!embedding) return null; // Safety check


    return {
      id: crypto.randomUUID(),
      vector: embedding,
      payload: {
        content: chunk,
        book: "OPENSTAX chemistry2e",
        chunk_index: index,
      },
    };
  }).filter(p => p !== null); // Remove any failed mappings

  // 6. Upsert to Qdrant (Qdrant handles large batches well, but splitting huge upserts is also good practice)
  // For now, a single upsert usually works for <10k points
  const UPSERT_BATCH_SIZE = 500;

  console.log(`Starting upsert for ${points.length} points...`);

  for (let i = 0; i < points.length; i += UPSERT_BATCH_SIZE) {
    const chunk = points.slice(i, i + UPSERT_BATCH_SIZE);

    console.log(`Upserting batch ${i / UPSERT_BATCH_SIZE + 1} (${chunk.length} points)...`);

    await client.upsert('craig_general_information', {
      wait: true,
      points: chunk,
    });
  }

  console.log("Upsert complete!");
  await client.upsert(craig, { points: points });
  console.log("Done!");
}

export const generateDataFromDataset = async () => {
  const craig = "craig_procedural_information";
  const qdrantClient = new QdrantClient({ url: "http://127.0.0.1:6333" });
  const openaiClient = new OpenAI();
  const splat = await loadQADataset();
  const payloads = await loadQADatasetPayloads();
  // const embeddingObjects = await getBatchedEmbeddings(splat, openaiClient);
  // await fs.writeFile("embedding_dump_qa.json",
  //   JSON.stringify(embeddingObjects.map(e => e.embedding))
  // );
  const fileString = readFileSync("./embedding_dump_qa.json", { encoding: "utf8" });
  const embeddingObjects = JSON.parse(fileString);
  const collectionExists = await qdrantClient.collectionExists(craig);
  if (!collectionExists.exists) {
    await qdrantClient.createCollection(craig, { vectors: { distance: "Cosine", size: 1536 } });
  }
  console.log(`There are ${payloads.length} payloads`);
  const points = payloads.map((payload, index) => {
    // We match by index because the arrays are aligned
    const embedding = embeddingObjects[index];
    return {
      id: crypto.randomUUID(),
      vector: embedding,
      payload: payload as any,
    };
  });
  // 6. Upsert to Qdrant (Qdrant handles large batches well, but splitting huge upserts is also good practice)
  // For now, a single upsert usually works for <10k points
  const UPSERT_BATCH_SIZE = 100;

  console.log(`Starting upsert for ${points.length} points...`);

  for (let i = 0; i < points.length; i += UPSERT_BATCH_SIZE) {
    const chunk = points.slice(i, i + UPSERT_BATCH_SIZE);

    console.log(`Upserting batch ${i / UPSERT_BATCH_SIZE + 1} (${chunk.length} points)...`);

    try {
      await qdrantClient.upsert('craig_procedural_information', {
        wait: true,
        points: chunk,
      });
    } catch (error) {
      const errStr = JSON.stringify(error);
      console.log(`QDRANT error: ${errStr}`)
    }
  }

  console.log("Upsert complete!");
}
