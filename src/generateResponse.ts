import "./instrumentation";
import * as readline from "readline/promises";
import { stdin as input, stdout as output } from "process";
import { OpenAI } from "openai"
import { QdrantClient } from "@qdrant/js-client-rest";
import { observeOpenAI } from "@langfuse/openai";
import type { QANode } from "./buildDatabaseByGemini";

type QAOnly = Pick<QANode, 'Question' | 'Answer' | 'Context'>;
type Message = OpenAI.Chat.Completions.ChatCompletionMessageParam;
const SYSYEM_PROMPT: Message = { content: "You are a chemistry consultant companion chatbot, you will be answering questions based on your knowledge. If you are asked a question that requires calculations NEVER ask for confirmation, calculate the result and return it. You will always be spoken to in spanish and you should always answer in spanish ", role: "system" };
const openaiClient = new OpenAI();
const openai = observeOpenAI(openaiClient);

const getGeneralChemistryContext = async (conceptLookup: string) => {
  console.log(`Tool called with argument: ${conceptLookup}`);
  const craig = "craig_general_information";
  const client = new QdrantClient({ url: 'http://127.0.0.1:6333' });
  const vector = await openai.embeddings.create({ input: conceptLookup, model: "text-embedding-3-small" });
  const innerVector = vector.data[0]?.embedding;
  if (!innerVector) throw new Error("Cannot embed user query");
  const results = await client.search(craig, {
    vector: innerVector,
    limit: 20,
  });
  const contextPreamble = "I will provide some contextual information for you to solve this problem:\n";
  const contextString = results
    .map((res) => res.payload?.content) // Extract the text
    .filter((text) => text !== undefined) // Safety check
    .join("\n\n---\n\n"); // Separate chunks visually for the LLM
  return contextPreamble + contextString
}

const getProceduralChemistryContext = async (conceptLookup: string) => {
  console.log(`Procedural Tool called with argument: ${conceptLookup}`);
  const craig = "craig_procedural_information";
  const client = new QdrantClient({ url: 'http://127.0.0.1:6333' });
  const vector = await openai.embeddings.create({ input: conceptLookup, model: "text-embedding-3-small" });
  const innerVector = vector.data[0]?.embedding;
  if (!innerVector) throw new Error("Cannot embed user query");
  const results = await client.search(craig, {
    vector: innerVector,
    limit: 20,
  });
  const contextPreamble = "I will provide some examples that show how similar problems to this may be solved :\n";
  const contextString = results
    .map((res) => res.payload?.content as QAOnly) // Extract the text
    .map((node) => JSON.stringify(node))
    .join("\n\n---\n\n"); // Separate chunks visually for the LLM
  return contextPreamble + contextString;
}

const tools: OpenAI.Chat.Completions.ChatCompletionTool[] = [
  {
    type: "function",
    function: {
      name: "getGeneralChemistryContext",
      description: "This tool is used to retrieve context information to respond to questions about chemistry. If the question seems to be an exercise you should not use this function",
      parameters: {
        type: "object",
        properties: {
          conceptLookup: {
            type: "string",
            description: "The concept in chemistry on which you need information to answer the question",
          }
        },
        required: ["conceptLookup"],
        additionalProperties: false,
      },
      strict: true,

    }
  },

  {
    type: "function",
    function: {
      name: "getProceduralChemistryContext",
      description: "This tool is used to retrieve contextual information that may be useful to solve exercise-like questions",
      parameters: {
        type: "object",
        properties: {
          conceptLookup: {
            type: "string",
            description: "The concept in chemistry on which you need information to answer the question",
          }
        },
        required: ["conceptLookup"],
        additionalProperties: false,
      },
      strict: true,

    }
  }
];
const availableTools: Record<string, Function> = {
  "getGeneralChemistryContext": getGeneralChemistryContext,
  "getProceduralChemistryContext": getProceduralChemistryContext
};
export async function chat() {
  const rl = readline.createInterface({ input, output })
  const chatHistory: Message[] = [SYSYEM_PROMPT];
  while (true) {
    const userInput = await rl.question("You: ");
    if (userInput.toLowerCase() === "exit") break;
    chatHistory.push({ role: "user", content: userInput });
    process.stdout.write("Bot: "); // Visual indicator
    try {
      const response = await openai.chat.completions.create({ messages: chatHistory, model: "gpt-4.1-nano", tools, tool_choice: "auto" });
      const responseMessage = response.choices[0]?.message;
      if (!responseMessage) throw new Error("Response missing");
      if (responseMessage.tool_calls) {
        chatHistory.push(responseMessage);
        const toolPromises = responseMessage.tool_calls.map(async (toolCall) => {
          try {
            if (toolCall.type === "function") {
              const fname = toolCall.function.name;
              const args = JSON.parse(toolCall.function.arguments);
              const lookup = availableTools[fname];
              if (!lookup) throw new Error("pwt");
              const toolResult = await lookup(args.conceptLookup);
              return {
                role: "tool",
                tool_call_id: toolCall.id,
                content: toolResult
              };
            }
          } catch (error) {
            throw new Error(`Error en toolPromises:\n${JSON.stringify(error)}`)
          }
        });
        const toolResults = await Promise.all(toolPromises);
        toolResults.forEach(toolResult => {
          if (toolResult) {
            chatHistory.push(toolResult as Message);
          }
        });

        const response = await openai.chat.completions.create({ model: "gpt-4.1-nano", messages: chatHistory, tools });
        const responseContent = response.choices[0]?.message.content;
        console.log(`Response content ${responseContent}`);
        chatHistory.push({ role: "assistant", content: responseContent });
      } else {
        const content = responseMessage.content || "";
        chatHistory.push({ role: "assistant", content });
        console.log(content);
      }

      console.log("\n"); // New line after stream finishes
    } catch (error) {
      console.error(`Openai error: ${error}`);
    }
  }


}
