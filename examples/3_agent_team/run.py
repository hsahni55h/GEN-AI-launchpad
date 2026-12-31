"""Demo 3: a team of agents, picked by a router or asked all at once.

Start the app first with `make demo`, then run:

    uv run python examples/3_agent_team/run.py

Set DEMO_BASE_URL to talk to an app on another address.
"""

import os

import httpx

API = os.environ.get("DEMO_BASE_URL", "http://127.0.0.1:8000") + "/api/v1"


def main() -> None:
    """Show /chat/orchestrate (one agent is picked) and /chat/fan-out (many at once)."""
    with httpx.Client(base_url=API, timeout=60) as client:
        print("== 1. Orchestrate: a router agent picks the right specialist ==")
        for question in ["What does our refund policy say?", "Write me a haiku about Mondays"]:
            reply = client.post("/chat/orchestrate", json={"message": question})
            reply.raise_for_status()
            data = reply.json()
            routing = data["routing"]
            print(f"You:    {question}")
            print(f"Router: send to '{routing['delegate_to']}' (intent: {routing['intent']},")
            print(f"        confidence {routing['confidence']}) because: {routing['reasoning']}")
            print(f"{data['agent_name']}: {data['output']['answer']}\n")

        print("== 2. Fan-out: several agents answer the same message at once ==")
        body = {"message": "Summarise our holiday policy", "agent_names": ["qa"]}
        reply = client.post("/chat/fan-out", json=body)
        reply.raise_for_status()
        for name, result in reply.json()["results"].items():
            print(f"{name}: {result['answer']}")
        for name, error in reply.json()["errors"].items():
            print(f"{name} failed: {error}")

        print("\n== 3. Asking for an agent that does not exist ==")
        body = {"message": "Hola", "agent_names": ["qa", "translator"]}
        reply = client.post("/chat/fan-out", json=body)
        print(f"HTTP {reply.status_code}: {reply.json()['message']}")
        print("Add your own agent with examples/5_build_your_own_agent.")


if __name__ == "__main__":
    main()
