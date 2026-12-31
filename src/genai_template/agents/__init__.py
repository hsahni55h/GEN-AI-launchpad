"""Agents: the LLM-powered workers that answer the user.

An agent is an LLM plus instructions and tools (functions the LLM may call,
such as a knowledge-base search). Built with pydantic-ai.

- base.py: AgentDeps (what every agent gets at run time) and the to_text() rule.
- qa_agent.py: the example question-answering agent; copy it to make your own.
- orchestrator.py: a router that picks the right agent, or runs several at once.
- tools/: functions agents can call.
"""
