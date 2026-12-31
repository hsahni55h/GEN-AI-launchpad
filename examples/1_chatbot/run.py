"""Demo 1: a chatbot that remembers the conversation.

Start the app first with `make demo`, then run:

    uv run python examples/1_chatbot/run.py

Set DEMO_BASE_URL to talk to an app on another address.
"""

import json
import os

import httpx

API = os.environ.get("DEMO_BASE_URL", "http://127.0.0.1:8000") + "/api/v1"


def main() -> None:
    """Have a short chat, stream one reply, then list saved conversations."""
    with httpx.Client(base_url=API, timeout=60) as client:
        print("== 1. Two messages in the same conversation ==")
        first = client.post("/chat", json={"message": "Hi, my name is Sara"})
        first.raise_for_status()
        conversation_id = first.json()["conversation_id"]
        print("You: Hi, my name is Sara")
        print("Bot:", first.json()["answer"]["answer"])

        # Sending the same conversation_id tells the app to load the history.
        second = client.post(
            "/chat", json={"message": "What's my name?", "conversation_id": conversation_id}
        )
        second.raise_for_status()
        print("You: What's my name?")
        print("Bot:", second.json()["answer"]["answer"])

        print("\n== 2. The same conversation, streamed piece by piece ==")
        print("You: Tell me a fun fact about the sea, in two sentences.")
        print("Bot: ", end="", flush=True)
        body = {
            "message": "Tell me a fun fact about the sea, in two sentences.",
            "conversation_id": conversation_id,
        }
        with client.stream("POST", "/chat/stream", json=body) as stream:
            stream.raise_for_status()
            event = "message"
            for line in stream.iter_lines():
                # Server-Sent Events: "event: <name>" then "data: <text>" lines.
                if line.startswith("event:"):
                    event = line.removeprefix("event:").strip()
                elif line.startswith("data:"):
                    data = line.removeprefix("data:").removeprefix(" ")
                    if event == "message":
                        print(data, end="", flush=True)
                    elif event == "error":
                        raise SystemExit(f"\nStream failed: {json.loads(data)}")
                elif not line:
                    event = "message"
        print()

        print("\n== 3. Saved messages in this conversation ==")
        messages = client.get(f"/sessions/{conversation_id}/messages").json()
        for message in messages:
            print(f"[{message['role']}] {message['content'][:70]}")

        print("\n== 4. Your latest conversations ==")
        for session in client.get("/sessions", params={"limit": 5}).json():
            print(f"{session['id']}  {session['title']}")


if __name__ == "__main__":
    main()
