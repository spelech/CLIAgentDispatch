import json
import os
import time
import uuid
from collections.abc import AsyncGenerator

from fastapi import APIRouter, Header, HTTPException, Response
from fastapi.responses import StreamingResponse

from cli_agent_dispatch.core.engine import engine
from cli_agent_dispatch.core.models import (
    ChatCompletionMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatCompletionUsage,
    ExecutorType,
    ModelCard,
    ModelListResponse,
    StreamChunk,
    TaskRequest,
)
from cli_agent_dispatch.core.session_store import session_store
from cli_agent_dispatch.executors.agy import build_agy_model_catalog, discover_agy_models
from cli_agent_dispatch.executors.t3 import (
    T3_STATIC_ALIASES,
    discover_t3_models,
    is_sre_incident_prompt,
)

router = APIRouter(prefix="/v1", tags=["OpenAI Compatibility"])

STATIC_MODEL_ALIASES = [
    "opencode",
    "opencode-default",
    "opencode-small",
    *T3_STATIC_ALIASES,
]

AVAILABLE_MODELS = [ModelCard(id=m) for m in STATIC_MODEL_ALIASES]


def _build_available_models(force_refresh: bool = False) -> list[ModelCard]:
    seen: set[str] = set()
    cards: list[ModelCard] = []

    def _add(
        model_id: str,
        *,
        reasoning_effort_levels: list[str] | None = None,
        default_reasoning_effort: str | None = None,
    ) -> None:
        if model_id and model_id not in seen:
            seen.add(model_id)
            cards.append(
                ModelCard(
                    id=model_id,
                    reasoning_effort_levels=reasoning_effort_levels or None,
                    default_reasoning_effort=default_reasoning_effort,
                )
            )

    for alias in ("opencode", "opencode-default", "opencode-small"):
        _add(alias)

    discovered = discover_agy_models(force_refresh=force_refresh)
    for spec in build_agy_model_catalog(discovered=discovered):
        _add(
            spec.litellm_model_name,
            reasoning_effort_levels=spec.reasoning_effort_levels,
            default_reasoning_effort=spec.default_reasoning_effort,
        )

    for t3_model in discover_t3_models():
        _add(t3_model)

    return cards


@router.get("/models", response_model=ModelListResponse, response_model_exclude_none=True)
async def list_models(refresh: bool = False) -> ModelListResponse:
    """List available local agent models for OpenAI-compatible clients."""
    return ModelListResponse(data=_build_available_models(force_refresh=refresh))


def _resolve_executor_and_model(model_name: str) -> tuple[ExecutorType, str | None]:
    raw = model_name.strip()
    for prefix in ("openai/", "litellm/"):
        if raw.lower().startswith(prefix):
            raw = raw[len(prefix) :].strip()
            break

    name_lower = raw.lower()
    if name_lower == "t3" or name_lower.startswith(("t3-", "t3/", "t3_")):
        return ExecutorType.T3, raw

    discovered = discover_agy_models()
    discovered_keys = {k.lower() for k in discovered.keys()} | {
        v.lower() for v in discovered.values()
    }
    for spec in build_agy_model_catalog(discovered=discovered, include_default_alias=False):
        discovered_keys.add(spec.base_slug.lower())
        discovered_keys.add(spec.litellm_model_name.lower())

    if (
        name_lower in discovered_keys
        or name_lower.startswith("agy-")
        or any(
            k in name_lower
            for k in [
                "agy",
                "neon",
                "carbon",
                "hydrogen",
                "claude",
                "gemini",
                "opus",
                "sonnet",
            ]
        )
    ):
        exec_type = ExecutorType.AGY
        model_override = raw
    else:
        exec_type = ExecutorType.OPENCODE
        if "small" in name_lower:
            model_override = "opencode-small"
        elif "default" in name_lower or "opencode" in name_lower:
            model_override = "opencode-default"
        else:
            model_override = raw
    return exec_type, model_override


def _format_prompt(messages: list[ChatCompletionMessage]) -> str:
    """Format full chat messages into an agent prompt."""
    prompt_lines = []
    for msg in messages:
        role = msg.role.capitalize()
        prompt_lines.append(f"{role}: {msg.content}")
    return "\n\n".join(prompt_lines)


def _extract_delta_turn(messages: list[ChatCompletionMessage]) -> str:
    """Extract the latest delta turn for follow-up turns in active sessions."""
    last_assistant_idx = -1
    for idx in range(len(messages) - 1, -1, -1):
        if messages[idx].role.lower() == "assistant":
            last_assistant_idx = idx
            break
    tail = [m for m in messages[last_assistant_idx + 1 :] if m.role.lower() != "system"]
    if tail:
        if len(tail) == 1 and tail[0].role.lower() == "user":
            return tail[0].content
        if any(m.role.lower() == "tool" for m in tail):
            return _format_prompt(tail)
        if all(m.role.lower() == "user" for m in tail):
            parts = [m.content for m in tail if m.content]
            return "\n\n".join(parts) if parts else tail[-1].content
        return _format_prompt(tail)
    for msg in reversed(messages):
        if msg.role.lower() == "user":
            return msg.content
    return messages[-1].content if messages else ""


async def _stream_chat_completion_sse(
    completion_id: str,
    model: str,
    stream_gen: AsyncGenerator[StreamChunk, None],
    client_session_id: str | None,
    exec_type: ExecutorType,
    ephemeral: bool = False,
    expires_at: float | None = None,
) -> AsyncGenerator[str, None]:
    created = int(time.time())

    async for chunk in stream_gen:
        if chunk.session_id and client_session_id:
            rec = await session_store.get_or_create(
                client_id=client_session_id,
                executor_type=exec_type,
                native_session_id=chunk.session_id,
                ephemeral=ephemeral,
                expires_at=expires_at,
            )
            if rec.native_session_id != chunk.session_id:
                await session_store.update_native_id(client_session_id, chunk.session_id)

        if chunk.reasoning_delta:
            reasoning_payload = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "reasoning_content": chunk.reasoning_delta,
                        },
                        "finish_reason": None,
                    }
                ],
            }
            yield f"data: {json.dumps(reasoning_payload)}\n\n"

        if chunk.delta:
            payload = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": chunk.delta},
                        "finish_reason": None,
                    }
                ],
            }
            yield f"data: {json.dumps(payload)}\n\n"

        if chunk.is_final:
            stop_payload = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": chunk.finish_reason or "stop",
                    }
                ],
            }
            yield f"data: {json.dumps(stop_payload)}\n\n"

    yield "data: [DONE]\n\n"


def is_heartbeat_turn(messages: list[ChatCompletionMessage]) -> bool:
    """Check if any user message represents an OpenClaw background heartbeat poll turn."""
    for msg in messages:
        content = msg.content or ""
        if (
            "[OpenClaw heartbeat poll]" in content
            or "Follow the heartbeat monitor scratch context" in content
        ):
            return True
    return False


def is_background_cron_turn(messages: list[ChatCompletionMessage]) -> bool:
    """Check if any message represents an OpenClaw background cron/dream/skill-review turn."""
    for msg in messages:
        content = msg.content or ""
        if (
            "__openclaw_memory_core_" in content
            or "Review this agent's Skill Workshop as a collection" in content
            or "[managed-by=memory-core." in content
        ):
            return True
    return False


@router.post("/chat/completions")
async def create_chat_completion(
    request: ChatCompletionRequest,
    response: Response,
    x_session_id: str | None = Header(default=None),
    x_thread_id: str | None = Header(default=None),
    x_session_affinity: str | None = Header(default=None),
    x_openclaw_session_id: str | None = Header(default=None),
    session_id_header: str | None = Header(default=None, alias="session_id"),
):
    """OpenAI-compatible chat completions endpoint delegating to OpenCode, agy, or T3."""
    if not request.messages:
        raise HTTPException(status_code=400, detail="Messages array cannot be empty.")

    exec_type, model_override = _resolve_executor_and_model(request.model)
    client_session_id = (
        request.session_id
        or request.user
        or x_session_id
        or x_thread_id
        or x_session_affinity
        or x_openclaw_session_id
        or session_id_header
    )

    native_session_id = None
    is_resumed_turn = False
    system_prompt = next((m.content for m in request.messages if m.role.lower() == "system"), None)

    if client_session_id:
        existing_session = await session_store.get(client_session_id)
        if existing_session and existing_session.native_session_id:
            native_session_id = existing_session.native_session_id
            exec_type = existing_session.executor_type
            is_resumed_turn = True

    # Heartbeat bypass check: avoid heavy T3 thread initialization for background polls
    if is_heartbeat_turn(request.messages):
        if exec_type == ExecutorType.T3:
            exec_type = ExecutorType.AGY
            model_override = "gemini-4-hydrogen-low"

        fast_inference = os.environ.get("OPENCLAW_HEARTBEAT_FAST_INFERENCE") == "1"
        if not fast_inference:
            completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            active_client_id = client_session_id or f"session_{uuid.uuid4().hex[:12]}"

            if request.stream:

                async def _stream_heartbeat_no_reply() -> AsyncGenerator[str, None]:
                    created = int(time.time())
                    chunk_payload = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": request.model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": "NO_REPLY"},
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(chunk_payload)}\n\n"
                    stop_payload = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": request.model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {},
                                "finish_reason": "stop",
                            }
                        ],
                    }
                    yield f"data: {json.dumps(stop_payload)}\n\n"
                    yield "data: [DONE]\n\n"

                resp = StreamingResponse(
                    _stream_heartbeat_no_reply(),
                    media_type="text/event-stream",
                )
                resp.headers["x-session-id"] = active_client_id
                resp.headers["Cache-Control"] = "no-cache"
                resp.headers["Connection"] = "keep-alive"
                return resp

            response.headers["x-session-id"] = active_client_id
            return ChatCompletionResponse(
                id=completion_id,
                created=int(time.time()),
                model=request.model,
                choices=[
                    ChatCompletionResponseChoice(
                        index=0,
                        message=ChatCompletionMessage(role="assistant", content="NO_REPLY"),
                        finish_reason="stop",
                    )
                ],
                usage=ChatCompletionUsage(
                    prompt_tokens=10,
                    completion_tokens=2,
                    total_tokens=12,
                ),
            )

    if is_resumed_turn:
        # Avoid quadratic history duplication by sending only the latest delta turn,
        # while keeping full history as fallback if the backing thread was archived or deleted.
        prompt_text = _extract_delta_turn(request.messages)
        system_text = None
        fallback_prompt = _format_prompt(request.messages)
        fallback_system_prompt = system_prompt
    else:
        prompt_text = _format_prompt(request.messages)
        system_text = system_prompt
        fallback_prompt = None
        fallback_system_prompt = None

    # SRE and background cron bypass check: never spawn T3 threads for SRE incidents or background maintenance
    is_sre = is_sre_incident_prompt(prompt_text) or is_sre_incident_prompt(system_text or "")
    is_bg_cron = is_background_cron_turn(request.messages)
    if exec_type == ExecutorType.T3 and (is_sre or is_bg_cron):
        exec_type = ExecutorType.AGY
        model_override = "gemini-4-hydrogen-low"

    is_ephemeral = is_sre or is_bg_cron
    expires_at = time.time() + 86400 if is_ephemeral else None

    completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    active_client_id = client_session_id or f"session_{uuid.uuid4().hex[:12]}"

    full_prompt_snapshot = fallback_prompt or prompt_text
    await session_store.get_or_create(
        client_id=active_client_id,
        executor_type=exec_type,
        native_session_id=native_session_id,
        metadata={
            "last_full_prompt": full_prompt_snapshot[-40000:],
            "last_user_turn": _extract_delta_turn(request.messages)[-8000:],
            "system_prompt": (system_prompt or "")[-12000:],
            "model": model_override or request.model,
            "recent_steps": [],
        },
        ephemeral=is_ephemeral,
        expires_at=expires_at,
    )

    task_req = TaskRequest(
        prompt=prompt_text,
        system_prompt=system_text,
        session_id=native_session_id,
        executor=exec_type,
        model=model_override,
        effort=request.effort or request.reasoning_effort,
        fallback_prompt=fallback_prompt,
        fallback_system_prompt=fallback_system_prompt,
        client_session_id=active_client_id,
    )

    if request.stream:
        stream_gen = engine.dispatch_stream(task_req)
        resp = StreamingResponse(
            _stream_chat_completion_sse(
                completion_id=completion_id,
                model=request.model,
                stream_gen=stream_gen,
                client_session_id=active_client_id,
                exec_type=exec_type,
                ephemeral=is_ephemeral,
                expires_at=expires_at,
            ),
            media_type="text/event-stream",
        )
        resp.headers["x-session-id"] = active_client_id
        resp.headers["Cache-Control"] = "no-cache"
        resp.headers["Connection"] = "keep-alive"
        return resp

    # Non-streaming execution
    result = await engine.dispatch(task_req)
    reply_content = (
        result.output
        if result.success
        else f"[Dispatch Error via {result.executor}]: {result.error}\n\n{result.output}"
    )

    # Persist session mapping
    resolved_native_id = result.session_id or native_session_id
    rec = await session_store.get_or_create(
        client_id=active_client_id,
        executor_type=exec_type,
        native_session_id=resolved_native_id,
        ephemeral=is_ephemeral,
        expires_at=expires_at,
    )
    if resolved_native_id and rec.native_session_id != resolved_native_id:
        await session_store.update_native_id(active_client_id, resolved_native_id)

    response.headers["x-session-id"] = active_client_id
    response.headers["x-native-session-id"] = str(resolved_native_id or "")

    return ChatCompletionResponse(
        id=completion_id,
        created=int(time.time()),
        model=request.model,
        choices=[
            ChatCompletionResponseChoice(
                index=0,
                message=ChatCompletionMessage(role="assistant", content=reply_content),
                finish_reason="stop",
            )
        ],
        usage=ChatCompletionUsage(
            prompt_tokens=len(prompt_text) // 4,
            completion_tokens=len(reply_content) // 4,
            total_tokens=(len(prompt_text) + len(reply_content)) // 4,
        ),
    )
