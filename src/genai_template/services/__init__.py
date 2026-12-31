"""Services: the steps between an API endpoint and the agents.

A service loads the conversation, runs the agent and saves the result, so
the API code only deals with HTTP and the agents only deal with answering.

- chat_service.py: one agent answers (POST /chat and /chat/stream).
- orchestrate_service.py: a router picks the agent, or several run at once.
- ingestion_service.py: adds documents to the knowledge base (POST /ingest).
"""
