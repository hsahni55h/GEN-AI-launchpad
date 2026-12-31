"""API: the HTTP endpoints of the app, built with FastAPI.

This layer stays thin. Each endpoint checks the request, finds the caller,
and hands the real work to a service in services/.

- router.py: joins all endpoint files into one router.
- auth.py: checks the API key and finds out who is calling.
- deps.py: small helpers routes ask for (current user, request ID).
- middleware.py: gives every request an ID and logs how long it took.
- exception_handlers.py: turns errors into one standard JSON shape.
- v1/: the endpoints themselves (chat, sessions, ingest, health).
"""
