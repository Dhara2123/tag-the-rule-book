"""AgentCore Runtime entrypoint. One invocation = one provision (one trace); runtimeSessionId = one document.

Local:   python -m agent.app            (serves POST /invocations on :8080)
Deploy:  see README (agentcore configure / launch)
"""
from __future__ import annotations

from typing import Any

from bedrock_agentcore.runtime import BedrockAgentCoreApp

from .service import Service

app = BedrockAgentCoreApp()
_service = Service()


@app.entrypoint
def invoke(payload: dict[str, Any], context: Any = None) -> dict[str, Any]:
    session_id = getattr(context, "session_id", None) if context is not None else None
    return _service.handle(payload, session_id=session_id)


if __name__ == "__main__":
    app.run()
