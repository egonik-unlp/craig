import "./instrumentation";
import "dotenv/config";
import { config } from "dotenv";
// import { generateDataFromBooks } from "./buildDatabase";
import { generateDataFromBooks, generateDataFromDataset } from "./buildDatabaseByGemini";
import { chat } from "./generateResponse";
async function main() {
  config();
  // await parseAtkinsBook();
  // await generateDataFromBooks();
  //  await generateDataFromDataset();
  await chat();
}

main()


