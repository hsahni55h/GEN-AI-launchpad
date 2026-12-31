"""Demo 2: chat with your own documents (RAG).

Start the app first with `make demo`, then run:

    uv run python examples/2_chat_with_docs/run.py

Set DEMO_BASE_URL to talk to an app on another address.
"""

import os

import httpx

API = os.environ.get("DEMO_BASE_URL", "http://127.0.0.1:8000") + "/api/v1"
SOURCE = "brightleaf_holiday_policy.txt"

# A made-up company policy, so a real AI cannot know it from its training.
POLICY = """Brightleaf Studios holiday policy.

Every employee gets 27 days of paid holiday a year, plus public holidays.

Up to 5 unused days can be carried over to the next year. They must be used by 31 March.

Holiday requests go to your team lead at least two weeks in advance, through the HR portal.

On your work anniversary you get one extra day off, called a Leaf Day."""


def ask(client: httpx.Client, question: str) -> None:
    """Ask the chatbot one question and print the answer and its sources."""
    reply = client.post("/chat", json={"message": question})
    reply.raise_for_status()
    answer = reply.json()["answer"]
    sources = ", ".join(c["source"] for c in answer["citations"]) or "(none)"
    print(f"You: {question}")
    print(f"Bot: {answer['answer']}")
    print(f"     sources: {sources}\n")


def main() -> None:
    """Add a document, ask about it, list documents, then remove it."""
    with httpx.Client(base_url=API, timeout=60) as client:
        print("== 1. Add a document to the knowledge base ==")
        body = {"text": POLICY, "source": SOURCE, "chunk_strategy": "paragraph", "chunk_size": 120}
        added = client.post("/ingest", json=body)
        added.raise_for_status()
        print(f"Added {SOURCE}: split into {added.json()['chunk_count']} chunks\n")

        print("== 2. Ask questions ==")
        ask(client, "How many days of paid holiday do Brightleaf employees get?")
        ask(client, "What is the capital of Australia?")

        print("== 3. Documents in the knowledge base ==")
        for source in client.get("/ingest/sources").json()["sources"]:
            print(f"- {source}")

        print("\n== 4. Remove the document ==")
        removed = client.delete(f"/ingest/{SOURCE}")
        removed.raise_for_status()
        print(f"Removed {removed.json()['chunks_removed']} chunks of {SOURCE}")


if __name__ == "__main__":
    main()
