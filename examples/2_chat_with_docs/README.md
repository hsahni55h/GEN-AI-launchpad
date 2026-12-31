# Demo 2: chat with your own documents (RAG)

## What it shows

RAG (retrieval-augmented generation) means: before the AI answers, the app
looks up the most relevant parts of your own documents and gives them to the
AI, so the answer is based on your data, not just what the AI learned in
training.

The demo:

1. Adds a made-up document, the "Brightleaf Studios holiday policy", to the
   knowledge base. The app splits it into chunks (small pieces of text) and
   stores them.
2. Asks a question the document answers, and prints the answer with its
   sources.
3. Asks an off-topic question ("What is the capital of Australia?").
4. Lists the documents in the knowledge base, then removes the policy again.

## Run it

```bash
make demo                                          # terminal 1
uv run python examples/2_chat_with_docs/run.py     # terminal 2
```

## What you'll see

With the fake AI, the answers are the placeholder `a` and no sources are
listed, because the fake AI does not write real answers. Adding, listing and
removing the document really happen:

```text
== 1. Add a document to the knowledge base ==
Added brightleaf_holiday_policy.txt: split into 4 chunks

== 2. Ask questions ==
You: How many days of paid holiday do Brightleaf employees get?
Bot: a
     sources: (none)

You: What is the capital of Australia?
Bot: a
     sources: (none)

== 3. Documents in the knowledge base ==
- brightleaf_holiday_policy.txt

== 4. Remove the document ==
Removed 4 chunks of brightleaf_holiday_policy.txt
```

With a real AI, the first answer says 27 days and lists
`brightleaf_holiday_policy.txt` as its source. Answers can differ a little
each run.

For the off-topic question, the agent's instructions
([qa_agent.yaml](../../prompts/system/qa_agent.yaml)) tell it to search the
knowledge base and, if it finds nothing, "say so honestly". They do not forbid
general knowledge, so many models still answer "Canberra", with no sources
(`openai:gpt-4.1-mini` did in our test). If your app must only answer from your documents, add a line such as
"Only answer from the knowledge base; otherwise say you don't know" to that
file.

## Use a real AI

Stop `make demo` (Ctrl+C) and start it again with a model:

```bash
LLM__MODEL=openai:gpt-4o-mini LLM__API_KEY=sk-... make demo          # OpenAI
LLM__MODEL=openai:llama3.2 LLM__BASE_URL=http://localhost:11434/v1 make demo   # local Ollama
```

See [demo 1](../1_chatbot/README.md#use-a-real-ai) for Claude and more.

`make demo` keeps the in-memory document store, which finds chunks by
matching words, not by meaning. That is enough for this demo. For search by
meaning, use a real embedding model and vector store; see
[vectorstore/](../../src/genai_template/vectorstore/README.md).

## Files that make it work

- [api/v1/ingest.py](../../src/genai_template/api/v1/ingest.py): the
  `/ingest` endpoints to add, list and remove documents.
- [services/ingestion_service.py](../../src/genai_template/services/ingestion_service.py):
  split, embed and store a document.
- [rag/](../../src/genai_template/rag/README.md): chunking and retrieval.
- [vectorstore/](../../src/genai_template/vectorstore/README.md): where the
  chunks are kept.
- [agents/tools/retrieval.py](../../src/genai_template/agents/tools/retrieval.py):
  the `search_knowledge_base` tool the agent calls before it answers.
