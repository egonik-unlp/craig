import "dotenv/config";
import { configDotenv } from "dotenv";
import { LlamaParseReader } from "llama-cloud-services";

configDotenv();
export const parseAtkinsBook = async () => {
  const reader = new LlamaParseReader({
    max_pages: 450,
    model: "openai-gpt-5-mini",
    language: "en",
  });
  const results = await reader.parse("./datasets/chemistry2e8011221.pdf")

  // parse() returns an array of ParseResult objects
  for (const result of results) {
    console.log(`Job ID: ${result.job_id}`);
    console.log(`File: ${result.file_path}`);
    console.log(`Completed: ${result.is_completed}`);
    console.log(`Number of pages: ${result.pages.length}`);
    console.log("---");

    // Access individual pages
    for (const page of result.pages) {
      // The page object structure depends on the parsing configuration
      // It may contain: text, md, images, layout, structuredData, etc.
      if (page.text) console.log("Text:", page.text);
      if (page.md) console.log("Markdown:", page.md);
      if (page.json) console.log("JSON:", page.json);
    }
  }
}

