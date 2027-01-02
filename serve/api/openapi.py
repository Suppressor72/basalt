"""The server's API as one OpenAPI 3.1 document, and the /docs and /redoc pages that render it.

The document is written to the routes the server answers; serve/tests/test_openapi.py holds the set of paths and
operations it must cover, so a route added without a word here fails a test. A request's schema says what a client
may send; the fields Basalt adds beyond OpenAI's own (the reasoning effort tiers, the thinking switches, the
penalties) are described in each request's text and kept by `additionalProperties`, where the model takes them.
The pages load Swagger UI and ReDoc from a CDN and ask them for `openapi.json` by a relative URL, so a server
behind a proxy prefix serves all three; the spec itself is answered by this process, and an offline server still
serves /openapi.json.
"""
from __future__ import annotations

from serve.api.logprobs import MAX_TOP

OPENAPI = "3.1.0"


# Why the server closed the thinking itself; absent when it ended on its own
_WRAP_UP = {"type": "string", "enum": ["budget", "loop"],
            "description": "first thinking stop: the token budget, or a loop (repetition, code-block limit or reopening after a forced close)"}


def _ref(name: str) -> dict:
    return {"$ref": f"#/components/schemas/{name}"}


def _object(**fields):
    """All listed fields are required. Extensions remain allowed."""
    return {"type": "object", "properties": fields, "required": list(fields)}


def _array(item):
    return {"type": "array", "items": item}


_STRING = {"type": "string"}
_INTEGER = {"type": "integer"}
_LIMIT = {"type": ["integer", "null"], "minimum": -1,
          "description": "0, -1 or null leaves the limit to the server."}


def _schemas(one_name: bool) -> dict:
    effort = ("The model's effort tiers are listed highest first in `reasoning.supported_efforts` at `/v1/models`. "
              "Depending on the model, `none` or `minimal` may still produce reasoning tokens.")
    text_part = {"type": "object", "properties": {"type": {"type": "string"}, "text": {"type": "string"}},
                 "required": ["type"]}
    image_part = {"type": "object", "properties": {"type": {"type": "string"},
                                                   "image_url": {"oneOf": [{"type": "string"},
                                                                           {"type": "object", "properties": {
                                                                               "url": {"type": "string"},
                                                                               "detail": {"type": "string"}}}]}},
                  "required": ["type", "image_url"]}
    image_uuid = {"type": "string", "minLength": 1, "maxLength": 1024,
                  "description": "an image identifier in this caller's image cache; a retained UUID names its original pixels"}
    image_url = {"oneOf": [{"type": "string", "minLength": 1},
                          {"type": "object", "properties": {"url": {"type": "string", "minLength": 1},
                                                           "detail": {"type": "string"}}, "required": ["url"]}]}
    image_types = ["image_url", "input_image", "image"]
    uuid_images = [_ref(name) for name in ("ImageUploadPart", "ImageReferencePart",
                                         "MessagesImageUploadPart", "MessagesImageReferencePart")]
    without_uuid_images = {"not": {"anyOf": [
        {"properties": {"type": {"enum": image_types}}, "required": ["type", "uuid"]},
        {"properties": {"type": {"enum": ["image_url", "input_image"]}, "image_url": {"type": "null"}},
         "required": ["type", "image_url"]}]}}
    # A namespace member or a flat Chat tool can omit the type. Top-level Responses tools must name it.
    flat_tool = {"type": "object", "properties": {
        "type": {"type": "string", "enum": ["function", "custom"]},
        "name": {"type": "string", "minLength": 1}, "description": {"type": "string"},
        "parameters": {"type": "object"}, "strict": {"type": "boolean"},
        "format": {"type": "object"}}, "required": ["name"]}
    response_tools = {"type": "array", "items": _ref("ResponsesTool")}
    messages = {"type": "array", "minItems": 1, "items": {
        "type": "object", "required": ["role"], "properties": {
            "role": {"enum": ["user", "assistant"]},
            "content": {"oneOf": [_STRING, _array(_ref("MessagesInputBlock"))]}}}}
    model = [] if one_name else ["model"]
    logprobs = {"logprobs": {"type": ["boolean", "null"]},
                "top_logprobs": {"type": ["integer", "null"], "minimum": 0, "maximum": MAX_TOP}}
    requires_logprobs = {
        "if": {"required": ["top_logprobs"], "properties": {"top_logprobs": {"type": "integer"}}},
        "then": _object(logprobs={"const": True})}
    token = dict(token=_STRING, logprob={"type": "number"}, bytes=_array(_INTEGER))
    entries = _array(_object(**token, top_logprobs=_array(_object(**token))))
    return {
        **_result_schemas(),
        "Error": {"type": "object", "required": ["error"], "properties": {
            "error": {"type": "object", "required": ["message"], "properties": {
            "message": {"type": "string"}, "type": {"type": "string"}, "param": {"type": ["string", "null"]},
            "code": {"type": ["string", "null"]}}}}},
        "Usage": {"type": "object", "required": ["prompt_tokens", "completion_tokens", "total_tokens"],
            "properties": {
            "prompt_tokens": {"type": "integer"}, "completion_tokens": {"type": "integer"},
            "total_tokens": {"type": "integer"},
            "prompt_tokens_details": {"type": "object", "properties": {"cached_tokens": {"type": "integer"}}},
            "completion_tokens_details": {"type": "object", "properties": {"reasoning_tokens": {"type": "integer"},
                                                                           "reasoning_wrap_up": _WRAP_UP}}}},
        "ResponseUsage": {"type": "object", "required": ["input_tokens", "output_tokens", "total_tokens"],
                          "properties": {
            "input_tokens": _INTEGER, "output_tokens": _INTEGER, "total_tokens": _INTEGER,
            "input_tokens_details": _object(cached_tokens=_INTEGER),
            "output_tokens_details": {"type": "object", "properties": {"reasoning_tokens": {"type": "integer"},
                                                                       "reasoning_wrap_up": _WRAP_UP}}}},
        "TextPart": text_part,
        "ImagePart": image_part,
        "ImageUploadPart": {"type": "object", "properties": {
            "type": {"enum": ["image_url", "input_image"]}, "image_url": image_url, "uuid": image_uuid},
            "required": ["type", "image_url"],
            "examples": [{"type": "image_url", "uuid": "frame-1",
                          "image_url": {"url": "https://example.com/frame.png"}}]},
        "ImageReferencePart": {"type": "object", "properties": {
            "type": {"enum": ["image_url", "input_image"]}, "image_url": {"type": "null"}, "uuid": image_uuid},
            "required": ["type", "image_url", "uuid"],
            "examples": [{"type": "image_url", "uuid": "frame-1", "image_url": None}]},
        "MessagesImageUploadPart": {"type": "object", "properties": {
            "type": {"const": "image"}, "uuid": image_uuid, "source": {"oneOf": [
                {"type": "object", "properties": {"type": {"const": "base64"}, "data": {"type": "string"},
                                                  "media_type": {"type": "string"}}, "required": ["type", "data"]},
                {"type": "object", "properties": {"type": {"const": "url"}, "url": {"type": "string", "minLength": 1}},
                 "required": ["type", "url"]}]}},
            "required": ["type", "source"],
            "examples": [{"type": "image", "uuid": "frame-1",
                          "source": {"type": "url", "url": "https://example.com/frame.png"}}]},
        "MessagesImageReferencePart": {"type": "object", "properties": {
            "type": {"const": "image"}, "uuid": image_uuid, "source": {"type": "null"}},
            "required": ["type", "uuid"], "examples": [{"type": "image", "uuid": "frame-1"}]},
        # anyOf, not oneOf: a text part matches the text variant and the permissive object alike, and oneOf would
        # refuse it for matching twice
        "ContentPart": {"anyOf": [text_part, image_part, {"type": "object", "properties": {
            "type": {"type": "string"},
            "video_url": {"oneOf": [{"type": "string"},
                                    {"type": "object", "properties": {"url": {"type": "string"}}}]},
            "timestamp_offset": {"type": "number", "minimum": 0, "default": 0,
                                 "description": "Seconds added to this video's time labels in the prompt."},
            "file_data": {"type": "string"}, "file_url": {"type": "string"}}}]},
        "ChatContentPart": {"anyOf": [
            {"allOf": [_ref("ContentPart"), without_uuid_images]}, *uuid_images]},
        "ChatMessage": {"type": "object", "properties": {
            "role": {"type": "string", "enum": ["system", "developer", "user", "assistant", "tool"]},
            "content": {"oneOf": [{"type": "string"}, {"type": "array", "items": _ref("ChatContentPart")},
                                  _ref("ChatContentPart"),
                                  {"type": "null"}]},
            "name": {"type": "string"}, "tool_call_id": {"type": "string"},
            "tool_calls": {"type": "array", "items": {"type": "object"}},
            "reasoning_content": {"type": "string"}, "reasoning": {"type": "string"}}, "required": ["role"]},
        "Tool": {**flat_tool, "required": ["type", "name"]},
        "ToolNamespace": {"type": "object", "required": ["type", "name"], "properties": {
            "type": {"const": "namespace"}, "name": {"type": "string", "minLength": 1},
            "description": {"type": ["string", "null"]}, "tools": {"type": "array", "items": flat_tool}}},
        "ResponsesTool": {"oneOf": [
            _ref("Tool"), _ref("ToolNamespace"),
            {"type": "object", "required": ["type"], "properties": {
                "type": {"const": "tool_search"}, "execution": {"const": "client"}, "name": {"const": "tool_search"},
                "description": {"type": "string"}, "parameters": {"type": "object"}}}]},
        # Chat Completions names a function tool's shape inside "function"; Responses and the custom tools name
        # it on the tool itself
        "ChatTool": {"anyOf": [
            {"type": "object", "properties": {
                "type": {"const": "function"},
                "function": {"type": "object", "properties": {
                    "name": {"type": "string"}, "description": {"type": "string"},
                    "parameters": {"type": "object"}, "strict": {"type": "boolean"}},
                    "required": ["name"]}},
                "required": ["type", "function"]},
            flat_tool],
            "additionalProperties": True},
        "CompletionRequest": {"type": "object", "properties": {
            "session_id": _STRING, "model": {"type": "string"},
            "prompt": {"oneOf": [{"type": "string"},
                                 {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 1}],
                       "description": "the raw prompt the model continues: a string, or a list of exactly one"},
            "suffix": {"type": "string", "description": "the text the model reads after the prompt"},
            "echo": {"type": "boolean"},
            "stream": {"type": "boolean", "description": "The last chunk carries `usage` and the finish reason before `[DONE]`."},
            "max_tokens": _LIMIT, "max_completion_tokens": _LIMIT,
            "stop": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]},
            "temperature": {"type": "number"}, "top_p": {"type": "number"}, "top_k": {"type": "integer"},
            "min_p": {"type": "number"}, "seed": {"type": "integer"},
            "presence_penalty": {"type": "number"}, "frequency_penalty": {"type": "number"},
            "repetition_penalty": {"type": "number"}, "penalty_last_n": {"type": "integer"},
            "grammar": {"type": "string"}, "grammar_schema": {"type": "object"}},
            "description": "Raw completions ignore `logprobs`, `top_logprobs` and `stream_options`. "
                           "Use `/v1/chat/completions` for these options.",
            "required": ["prompt"], "additionalProperties": True},
        # /v1/completions/stream's first body line: what /v1/completions takes, less the prompt - the input
        # arrives as the lines after it. The raw samplers /v1/completions takes are taken as well.
        "SessionRequest": {"type": "object", "properties": {
            "session_id": _STRING, "model": {"type": "string"},
            "stream": {"type": "boolean",
                       "description": "true (the default): the session answers as text/event-stream events; "
                                      "false: the whole session as one JSON object"},
            "max_tokens": _LIMIT, "max_completion_tokens": _LIMIT,
            "stop": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}],
                     "description": "string stops; a token-id session (prompt_tokens) takes none - a stop can "
                                    "cut a token, which the session's token-id continuation cannot represent exactly"},
            "grammar": {"type": "string"}, "grammar_schema": {"type": "object"}},
            "additionalProperties": True},
        "ChatRequest": {"type": "object", **requires_logprobs, "properties": {
            "model": {"type": "string", "description": "the loaded model's alias; one model loaded: any name"},
            "messages": {"type": "array", "minItems": 1, "items": _ref("ChatMessage")},
            "stream": {"type": "boolean", "description": "the reply as server-sent events: one `chat.completion.chunk` per step, a final `usage` chunk under `stream_options`"},
            "stream_options": {"type": "object", "properties": {"include_usage": {"type": "boolean"}}},
            "stream_tool_args": {"type": "boolean", "description": "Mistral 5: stream tool argument deltas while the call is generated; only JSON true enables streaming; the final call is still validated"},
            "temperature": {"type": "number"}, "top_p": {"type": "number"}, "top_k": {"type": "integer"},
            "min_p": {"type": "number"}, "seed": {"type": "integer"},
            "max_tokens": _LIMIT, "max_completion_tokens": _LIMIT,
            "stop": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]},
            "presence_penalty": {"type": "number"}, "frequency_penalty": {"type": "number"},
            "repetition_penalty": {"type": "number", "description": "Basalt's own: the multiplier on the last `penalty_last_n` tokens' picks"},
            "penalty_last_n": {"type": "integer", "description": "Basalt's own: the window `repetition_penalty` reads"},
            **logprobs,
            "tools": {"type": "array", "items": _ref("ChatTool")},
            "tool_choice": {"description": "\"auto\", \"none\", \"required\", one tool, or `{\"type\": \"allowed_tools\", \"mode\": ..., \"tools\": [...]}`"},
            "parallel_tool_calls": {"type": "boolean"},
            "response_format": {"type": "object", "properties": {
                "type": {"type": "string", "enum": ["text", "json_object", "json_schema"]},
                "json_schema": {"type": "object"}},
                "description": "`json_object` and `json_schema` are held to their schema by the engine's grammar"},
            "reasoning_effort": {"type": "string", "description": effort},
            "reasoning_budget_tokens": {"type": "integer", "description": "Thinking token limit. Omit to use the server settings. An explicit value of zero or less removes the thinking limit and opts out of the answer reserve."},
            "thinking": {"type": "boolean", "description": "Basalt's own: the thinking switch a request names"},
            "thinking_temperature": {"type": "number", "description": "Basalt's own: the thinking block's sampling"},
            "session_id": {"type": "string", "description": "Basalt's own: the conversation the request continues"},
            "enable_thinking": {"type": "boolean", "description": "llama.cpp's name for `thinking`"}},
            "required": ["messages", *model], "additionalProperties": True},
        "ChatLogprobs": {"type": "object", "required": ["content"], "properties": {
            "content": entries, "reasoning_content": entries, "tool_calls": _array(_object(index=_INTEGER, content=entries))}},
        "ChatCompletion": {"type": "object", "required": ["id", "object", "created", "model", "choices", "usage"],
            "properties": {
            "id": _STRING, "object": {"const": "chat.completion"}, "created": _INTEGER,
            "model": {"type": "string"},
            "choices": {"type": "array", "items": {"type": "object",
                "required": ["index", "message", "finish_reason"], "properties": {
                "logprobs": _ref("ChatLogprobs"),
                "index": {"type": "integer"},
                "message": {"type": "object", "properties": {
                    "role": {"type": "string"}, "content": {"type": ["string", "null"]},
                    "tool_calls": {"type": "array"}, "reasoning_content": {"type": ["string", "null"]}}},
                "finish_reason": {"type": ["string", "null"]}}}},
            "timings": _ref("ResponseTimings"), "usage": _ref("Usage")}},
        "ChatChunk": {"type": "object", "required": ["id", "object", "created", "model", "choices"],
            "properties": {
            "id": _STRING, "object": {"const": "chat.completion.chunk"}, "created": _INTEGER,
            "model": {"type": "string"},
            "choices": {"type": "array", "items": {"type": "object",
                "required": ["index", "delta", "finish_reason"], "properties": {
                "logprobs": _ref("ChatLogprobs"),
                "index": {"type": "integer"},
                "delta": {"type": "object", "properties": {
                    "role": {"type": "string"}, "content": {"type": ["string", "null"]},
                    "tool_calls": {"type": "array"}, "reasoning_content": {"type": ["string", "null"]}}},
                "finish_reason": {"type": ["string", "null"]}}}},
            "timings": _ref("ResponseTimings"), "usage": {"oneOf": [_ref("Usage"), {"type": "null"}]}}},
        "ResponsesContentPart": {"anyOf": [
            {"allOf": [_ref("ContentPart"), without_uuid_images]},
            _ref("ImageUploadPart"), _ref("ImageReferencePart")]},
        "ResponsesInputItem": {"oneOf": [
            {"type": "object", "required": ["type"], "properties": {
                "type": {"enum": ["compaction", "context_compaction"]}},
             "description": "Opaque history needs readable conversation items alongside it."},
            _object(type={"const": "agent_message"}, content=_array({"oneOf": [
                _object(type={"const": "input_text"}, text=_STRING),
                _object(type={"const": "encrypted_content"})]})),
            {"type": "object", "required": ["role"], "properties": {"type": {"const": "message"},
                "role": {"enum": ["user", "assistant", "system", "developer"]},
                                              "content": {"oneOf": [{"type": "string"},
                                                                    {"type": "array", "items": _ref("ResponsesContentPart")}]}}},
            {"type": "object", "required": ["type"], "properties": {"type": {"const": "reasoning"}, "summary": {"type": "array"},
                                              "content": {"type": "array"}}},
            {"type": "object", "required": ["type", "name"], "properties": {
                "type": {"const": "function_call"}, "call_id": {"type": "string"}, "name": {"type": "string", "minLength": 1},
                "namespace": {"type": ["string", "null"]}, "arguments": {"type": ["string", "object"]}}},
            {"type": "object", "required": ["type", "name"], "properties": {
                "type": {"const": "custom_tool_call"}, "call_id": {"type": "string"}, "name": {"type": "string", "minLength": 1},
                "namespace": {"type": ["string", "null"]}, "input": {"type": "string"}}},
            {"type": "object", "required": ["type"], "properties": {
                "type": {"const": "tool_search_call"}, "call_id": {"type": "string"}, "execution": {"const": "client"},
                "arguments": {"type": ["object", "string"]}}},
            {"type": "object", "required": ["type"], "properties": {
                "type": {"const": "tool_search_output"}, "call_id": {"type": "string"}, "execution": {"const": "client"},
                "tools": {"oneOf": [{"type": "string"},
                                    {"type": "array", "items": {"oneOf": [flat_tool, _ref("ToolNamespace")]}}]}}},
            {"type": "object", "required": ["type", "tools"], "properties": {
                "type": {"const": "additional_tools"}, "tools": response_tools}},
            {"type": "object", "required": ["type"], "properties": {
                "type": {"enum": ["function_call_output", "custom_tool_call_output"]}, "call_id": {"type": "string"},
                "output": {"description": "Tool output may include input_image parts with UUIDs.",
                           "anyOf": [{"type": "string"}, _ref("ResponsesContentPart"),
                                     {"type": "array", "items": {"anyOf": [
                                         {"type": "string"}, _ref("ResponsesContentPart")]}}]}}}]},
        "ResponsesRequest": {"type": "object", "properties": {
            "session_id": _STRING, "model": {"type": "string"},
            "input": {"oneOf": [{"type": "string"}, {"type": "array", "items": _ref("ResponsesInputItem")}]},
            "instructions": {"oneOf": [{"type": "string"},
                                       {"type": "array", "items": _ref("ResponsesContentPart")}]},
            "stream": {"type": "boolean", "description": "the reply as server-sent events of typed `response.*` events; a reasoning item's thinking rides one channel: `reasoning_summary_text` when `reasoning.summary` asks for a summary, else `reasoning_text`"},
            "stream_options": {"type": "object"},
            "stream_tool_args": {"type": "boolean", "description": "Mistral 5: stream tool argument deltas while the call is generated; only JSON true enables streaming; the final call is still validated"},
            "tools": response_tools,
            "tool_choice": {"description": "as on Chat Completions"},
            "reasoning": {"type": "object", "properties": {
                "effort": {"description": effort},
                "summary": {"type": ["string", "null"], "enum": ["auto", "concise", "detailed", "none", None], "description": "`auto`, `concise` or `detailed` sends the thinking only on the summary channel (the item's `summary`, the `response.reasoning_summary_*` events), the raw thinking whatever the level; omitted, `null` or `none` sends it only as `reasoning_text` (the item's `content`, the `response.reasoning_text.*` events)"}}},
            "text": {"type": "object", "properties": {"format": {"type": "object"}}},
            "max_output_tokens": {"type": ["integer", "null"], "minimum": -1,
                "description": "Use a positive integer. Only servers with a configured output limit allow 0 and -1."},
            "top_logprobs": logprobs["top_logprobs"],
            "include": {"type": "array", "items": {"type": "string"},
                        "description": "`message.output_text.logprobs` and `reasoning.encrypted_content`"},
            "temperature": {"type": "number"}, "top_p": {"type": "number"}, "top_k": {"type": "integer"},
            "seed": {"type": "integer"},
            "store": {"type": "boolean", "description": "the server keeps nothing: a `store: true` is answered and not retrievable"},
            "parallel_tool_calls": {"type": "boolean"},
            "previous_response_id": {"enum": [None, ""], "description": "Stateless. Send the whole conversation."},
            "conversation": {"enum": [None, "", {}]}, "prompt": {"enum": [None, {}]},
            "background": {"enum": [False, None], "description": "Use stream or wait for the answer."}},
            "required": ["input", *model], "additionalProperties": True},
        "ResponseTimings": {"type": "object", "description": "Engine timings when reported. Durations are in milliseconds.",
                            "properties": {
            "cache_n": {"type": "integer"}, "prompt_n": {"type": "integer"}, "prompt_ms": {"type": "number"},
            "prompt_per_token_ms": {"type": ["number", "null"]}, "prompt_per_second": {"type": ["number", "null"]},
            "predicted_n": {"type": "integer"}, "predicted_ms": {"type": "number"},
            "predicted_per_token_ms": {"type": ["number", "null"]}, "predicted_per_second": {"type": ["number", "null"]},
            "read_ms": {"type": "number"}, "read_per_second": {"type": ["number", "null"]},
            "decode_windows": {"type": "integer"}, "decode_window_tokens": {"type": "integer"},
            "draft_n": {"type": "integer"}, "draft_n_accepted": {"type": "integer"}}},
        "ResponseObject": {"type": "object", "required": ["id", "object", "created_at", "status", "model", "output", "usage"],
            "properties": {
            "id": {"type": "string"}, "object": {"const": "response"}, "created_at": {"type": "integer"},
            "status": {"type": "string", "enum": ["completed", "failed", "in_progress", "incomplete"]},
            "error": {"type": ["object", "null"]}, "incomplete_details": {"type": ["object", "null"]},
            "model": {"type": "string"}, "output": {"type": "array", "items": {"type": "object"}},
            "usage": {"oneOf": [_ref("ResponseUsage"), {"type": "null"}]},
            "timings": _ref("ResponseTimings"), "store": {"const": False}},
            "if": {"properties": {"status": {"enum": ["completed", "incomplete"]}}},
            "then": {"properties": {"usage": _ref("ResponseUsage")}}},
        "MessagesBlock": {"oneOf": [
            {"type": "object", "required": ["type"], "properties": {"type": {"const": "text"}, "text": {"type": "string"}}},
            {"type": "object", "required": ["type"], "properties": {"type": {"const": "thinking"}, "thinking": {"type": "string"},
                                              "signature": {"type": "string"}}},
            {"type": "object", "required": ["type"], "properties": {"type": {"const": "tool_use"}, "id": {"type": "string"},
                                              "name": {"type": "string"}, "input": {"type": "object"}}},
            {"type": "object", "required": ["type"], "properties": {"type": {"const": "tool_result"}, "tool_use_id": {"type": "string"},
                                              "is_error": {"type": "boolean"}, "content": {}}}]},
        "MessagesInputBlock": {"anyOf": [
            {"allOf": [_ref("MessagesBlock"), without_uuid_images]}, *uuid_images]},
        "MessagesRequest": {"type": "object", **requires_logprobs, "properties": {
            **logprobs,
            "session_id": _STRING, "model": {"type": "string"},
            "messages": messages,
            "max_tokens": _LIMIT,
            "stream": {"type": "boolean", "description": "server-sent events of Anthropic's `message_*` events"},
            "stream_tool_args": {"type": "boolean", "description": "Mistral 5: stream tool argument deltas while the call is generated; only JSON true enables streaming; the final call is still validated"},
            "system": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "object"}}]},
            "tools": {"type": "array", "items": {"type": "object"}},
            "tool_choice": {"type": "object", "description": "`disable_parallel_tool_use: true` limits a reply to one tool call, as `parallel_tool_calls: false` does on Chat Completions; both hold only where the reply has a grammar (the `grammar` setting on, or `strict: true`)"},
            "thinking": {"type": "object", "properties": {"type": {"type": "string", "enum": ["enabled", "disabled"]},
                                                          "budget_tokens": {"type": "integer"}}},
            "temperature": {"type": "number"}, "top_p": {"type": "number"}, "top_k": {"type": "integer"},
            "stop_sequences": {"type": "array", "items": {"type": "string"}}},
            "required": ["messages", *model], "additionalProperties": True},
        "CountTokensRequest": {"type": "object", "properties": {
            "session_id": _STRING, "model": _STRING,
            "messages": messages,
            "system": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "object"}}]},
            "tools": {"type": "array", "items": {"type": "object"}},
            "tool_choice": {"type": "object"},
            "thinking": {"type": "object", "properties": {"type": {"type": "string", "enum": ["enabled", "disabled"]},
                                                          "budget_tokens": {"type": "integer"}}}},
            "required": ["messages", *model], "additionalProperties": True},
        "CountTokensResponse": {"type": "object", "required": ["input_tokens"],
            "properties": {"input_tokens": {"type": "integer"}}},
        "MessagesResponse": {"type": "object", "required": ["id", "type", "role", "model", "content", "stop_reason", "stop_sequence", "usage"],
            "properties": {
            "model": _STRING, "id": _STRING, "type": {"const": "message"}, "role": {"const": "assistant"},
            "logprobs": _ref("ChatLogprobs"),
            "content": {"type": "array", "items": _ref("MessagesBlock")},
            "stop_reason": {"type": ["string", "null"]},
            "stop_sequence": {"type": ["string", "null"]},
            "usage": {"type": "object", "required": ["input_tokens", "output_tokens"], "properties": {"input_tokens": {"type": "integer"},
                                                       "output_tokens": {"type": "integer"},
                                                       "reasoning_wrap_up": _WRAP_UP}}}},
        "Model": {"type": "object", "required": ["id", "object", "created", "owned_by", "status", "meta"], "properties": {
            "id": {"type": "string"}, "object": {"const": "model"}, "created": {"type": "integer"},
            "owned_by": {"type": "string"}, "source": {"type": "string"},
            "status": {"type": "object", "required": ["value"], "properties": {
                "value": {"type": "string", "enum": ["starting", "loading", "loaded", "unloaded", "failed"],
                          "description": "starting while the server checks the model; loading while it loads or wakes"},
                "error": {"type": "string", "description": "why the check or load failed"}}},
            "asleep": {"type": "boolean"},
            "parked_mib": {"type": ["integer", "null"], "description": "RAM held for a parked model, null if not parked"},
            "running": {"type": "integer", "description": "requests granted to this model with max-loaded-models above one"},
            "queued": {"type": "integer", "description": "requests waiting for this model with max-loaded-models above one"},
            "basalt": {"type": "object", "properties": {
                "gpus": {"type": "integer"}, "gpu_ids": {"type": "array", "items": {"type": "integer"}},
                "kv": {"type": "string"}, "slots": {"type": "integer"}, "video": {"type": "boolean"}}},
            "elastic_kv_ceiling": {"type": "integer", "minimum": 0,
                                   "description": "live shared KV capacity in tokens when below one context, outside replica pools"},
            "context_length": {"type": "integer", "description": "omitted when the context is not yet known"},
            "meta": {"type": "object", "required": ["n_ctx"], "properties": {
                "n_ctx": {"type": "integer", "description": "context length, or 0 if unknown"}}},
            "architecture": {"type": "object", "required": ["input_modalities", "output_modalities"], "properties": {
                "input_modalities": {"type": "array", "items": {"type": "string", "enum": ["text", "image", "video"]}},
                "output_modalities": {"type": "array", "items": {"type": "string", "enum": ["text"]}}}},
            "kv": {"type": "object", "properties": {
                "supported": {"type": "array", "items": {"type": "string"}},
                "default": {"type": "string"},
                "experimental": {"type": "array", "items": {"type": "string"}}}},
            "parent": {"type": "string", "description": "an adapter entry: the id of the model whose engine it runs on"},
            "reasoning": {"type": "object", "properties": {
                "supported_efforts": {"type": "array", "items": {"type": "string"}},
                "default_effort": {"type": ["string", "null"], "description": "the level a request naming no effort gets, one of supported_efforts; null for a model with no effort levels"}}}}},
        "ModelList": {"type": "object", "required": ["object", "data", "models"], "properties": {
            "object": {"const": "list"}, "data": {"type": "array", "items": _ref("Model")},
            "models": {"type": "array", "items": _ref("Model")}}},
        "TokenizeRequest": {"type": "object", "properties": {
            "model": _STRING, "content": {"type": "string"},
            "parse_special": {"type": "boolean", "description": "special-token text read as its token (the default)"}},
            "required": ["content"]},
        "Tokens": {"type": "object", "required": ["tokens"],
            "properties": {"tokens": {"type": "array", "items": {"type": "integer"}}}},
        "DetokenizeRequest": {"type": "object", "properties": {
            "model": _STRING, "tokens": {"type": "array", "items": {"type": "integer", "minimum": 0}}}, "required": ["tokens"]},
        "KoboldRequest": {"type": "object", "required": ["prompt"], "properties": {
            "model": _STRING, "prompt": _STRING, "max_length": _LIMIT, "session_id": _STRING,
            "stop_sequence": _array(_STRING), "trim_stop": {"type": "boolean", "default": True},
            "temperature": {"type": "number"}, "top_p": {"type": "number"}, "top_k": _INTEGER,
            "rep_pen": {"type": "number"}, "rep_pen_range": _INTEGER, "sampler_seed": _INTEGER},
            "description": "Use stop_sequence for stops. The OpenAI stop field is ignored."},
        "KoboldCountRequest": {"type": "object", "required": ["prompt"],
                               "properties": {"prompt": _STRING, "model": _STRING}},
        "ControlRequest": {"type": "object", "properties": {
            "model": {"type": "string", "description": "Configured model id. Defaults to the shown model."}}},
        "VramRequest": {"type": "object", "properties": {
            "reserve_mib": {"type": ["integer", "null"], "minimum": 0,
                            "description": "Reserve across models in MiB. Omit or send null to restore startup settings."}}},
        "AnswerNowRequest": {"type": "object", "properties": {"request_id": _STRING, "session_id": _STRING},
                             "description": "Supply request_id (takes priority), session_id or a session header."},
        "SleepRequest": {"type": "object", "properties": {
            "model": {"type": "string", "description": "sleep this model alone"},
            "wait_s": {"type": "number", "minimum": 0, "maximum": 3600, "default": 0,
                       "description": "seconds for running and queued requests to finish before sleeping all models"}},
            "maxProperties": 1, "additionalProperties": False},
        "WakeRequest": {"type": "object", "properties": {
            "model": {"type": "string", "description": "wake this model alone"},
            "gpu": {"type": "integer", "minimum": 0,
                    "description": "Explicitly migrate one sleeping engine to this physical NVIDIA GPU index"}},
            "additionalProperties": False},
        "PauseRequest": {"type": "object", "properties": {
            "unload": {"type": "boolean",
                       "description": "unload loaded models too. Retry if busy while a request runs or waits"}},
            "additionalProperties": False},
        "Health": {"type": "object", "required": ["status"],
            "properties": {
            "service": _STRING, "startup": {"type": "object"}, "status": {"type": "string"}, "model": {"type": "string"}, "max_context": {"type": "integer"},
            "context_limited": {"type": "boolean", "description": "present and true when the shown model reports a reduced KV ceiling"},
            "images": {"type": "boolean"}, "api_key": {"type": "boolean"}, "loaded": {"type": "boolean"},
            "loading": {"type": "boolean"}, "percent": {"type": ["number", "null"]},
            "progress": {"type": ["number", "null"]}, "message": {"type": ["string", "null"]}}},
    }


def _result_schemas() -> dict:
    envelope = {"id": _STRING, "created": _INTEGER, "model": _STRING}
    text_choice = _object(index=_INTEGER, text=_STRING, finish_reason={"type": ["string", "null"]})
    text_choice["properties"]["stop_reason"] = {"type": ["string", "null"]}
    chunk = _object(chunk=_INTEGER, text=_STRING)
    chunk["properties"].update(finish=_STRING, prompt_tokens=_INTEGER, completion_tokens=_INTEGER, reused=_INTEGER)
    service = _object(service=_STRING, model=_STRING, loaded={"type": "boolean"}, loading={"type": "boolean"},
                      engine={"type": ["string", "null"]}, status=_STRING)
    models = _array(_ref("Model"))
    return {
        "Completion": _object(**envelope, object={"const": "text_completion"}, choices=_array(text_choice),
                              usage=_ref("Usage")),
        "CompletionChunk": {"type": "object", "required": [*envelope, "object", "choices"], "properties": {
            **envelope, "object": {"const": "text_completion.chunk"}, "choices": _array(text_choice),
            "usage": _ref("Usage")}},
        "SessionInput": {"type": "object", "properties": {
            "prompt": _STRING, "prompt_tokens": _array(_INTEGER), "max_tokens": _LIMIT,
            "sampling": {"type": "object"}, "multi_modal_data": _object(image=_STRING)},
            "oneOf": [{"required": ["prompt"], "not": {"anyOf": [{"required": ["prompt_tokens"]},
                                                                  {"required": ["multi_modal_data"]}]}},
                      {"required": ["prompt_tokens"], "not": {"required": ["prompt"]}}]},
        "SessionResponse": _object(**envelope, object={"const": "completion.session"}, text=_STRING,
                                   chunks=_array(chunk), usage=_ref("Usage")),
        "SessionEvent": {"oneOf": [_object(chunk=_INTEGER, text=_STRING), _object(chunk=_INTEGER, done={"type": "object"}),
                                   {"type": "object", "required": ["done"], "properties": {"done": {"type": "object"}},
                                    "not": {"required": ["chunk"]}}]},
        "KoboldResponse": _object(results=_array(_object(text=_STRING))),
        "KoboldEvent": {"oneOf": [_object(token=_STRING), _object(text=_STRING, events={"type": "null"},
                                                                  finish_reason=_STRING)]},
        "MessagesEvent": _object(type={"enum": ["message_start", "content_block_start", "content_block_delta",
                                                "content_block_stop", "message_delta", "message_stop", "ping"]}),
        "ResponseEvent": {"type": "object", "required": ["type", "sequence_number"], "properties": {
            "type": {"type": "string", "pattern": "^response[.]"}, "sequence_number": _INTEGER,
            "response": _ref("ResponseObject"), "timings": _ref("ResponseTimings")},
            "if": {"properties": {"type": {"enum": ["response.created", "response.in_progress",
                                                    "response.completed", "response.incomplete", "response.failed"]}}},
            "then": {"required": ["response"]}},
        "Metrics": _object(engine={"type": "object"}, live={"type": "object"}, requests=_array({"type": "object"}),
                           models=models, totals={"type": "object"}, started=_INTEGER),
        "Props": _object(default_generation_settings={"type": "object"}, total_slots=_INTEGER, model_alias=_STRING,
                         chat_template=_STRING, modalities={"type": "object"}, is_sleeping={"type": "boolean"},
                         basalt={"type": "object"}),
        "Slots": _array(_object(id=_INTEGER, n_ctx=_INTEGER, is_processing={"type": "boolean"}, state=_STRING)),
        "Status": {"type": "object", "required": ["busy", "queued"], "properties": {
            "busy": {"type": "boolean"}, "queued": _INTEGER, "phase": {"type": ["string", "null"]},
            "generated": _INTEGER, "elapsed_s": {"type": "number"}, "tokens_per_s": {"type": "number"}}},
        "ServerStatus": {"type": "object", "required": ["service", "models", "engine", "swap"], "properties": {
            **{k: v for k, v in service["properties"].items() if k != "status"},
            "models": models, "swap": {"type": ["object", "null"]}, "startup": {"type": "object"}}},
        "ModelControl": service,
        "SleepStatus": {"type": "object", "required": ["status"], "properties": {"status": _STRING, "reason": _STRING}},
        "PauseStatus": {"type": "object", "required": ["status"], "properties": {
            "status": {"const": "paused"}, "unload": _STRING}},
        "VramStatus": {"type": "object", "required": ["status"], "properties": {
            "status": _STRING, "reserve_mib": {"type": ["integer", "null"]}, "note": _STRING,
            "models": _array({"type": "object"}), "replicas": _array({"type": "object"})}},
        "CacheStatus": _object(status={"const": "ok"}, conversations=_INTEGER, ram_mib=_INTEGER,
                               disk_conversations=_INTEGER, disk_mib=_INTEGER,
                               models=_array(_object(model=_STRING, status=_STRING))),
        "AnswerNow": _object(object={"const": "answer_now"}, request_id=_STRING, state=_STRING),
    }


_ERRORS = {
    400: "invalid request", 401: "missing or wrong API key", 403: "origin or host refused",
    404: "unknown model or request", 408: "request body timeout", 409: "operation unavailable or busy",
    413: "body too large", 415: "unsupported content type", 429: "queue full",
    500: "server error", 501: "operation unsupported", 503: "unavailable, starting, paused or queue timed out",
    504: "engine control timed out",
}


def _json_response(description, schema):
    return {"description": description, "content": {"application/json": {"schema": schema}}}


def _error(code):
    result = _json_response(_ERRORS[code], _ref("Error"))
    if code in (429, 503):
        result["headers"] = {"Retry-After": {"description": "Seconds to wait when the refusal is temporary.",
                                              "schema": {"type": "integer", "minimum": 0}}}
    return result


def _stream(event, description):
    # OpenAPI 3.1 schema describes the wire body. The extension describes decoded data records.
    error = _ref("Error")
    if event == "ResponseEvent":
        error = _object(type={"const": "error"}, message=_STRING)
    return {"schema": {"type": "string", "description": (
        "Server-sent events. Ignore keep-alive comments. Each data line carries JSON except for [DONE] "
        "where indicated. Errors after headers arrive in the stream. " + description)},
        "x-event-schema": {"oneOf": [_ref(event), error]}}


def _paths(keyed, session_headers) -> dict:
    image_session = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
    image_session_parameter = {
        "name": "X-Basalt-Image-Session", "in": "header", "required": False, "schema": image_session,
        "description": "Optional, case-insensitive HTTP header. Without an API key, send the image-session token "
                       "returned by an earlier UUID image upload. With an API key, images belong to that key."}
    image_session_headers = {"X-Basalt-Image-Session": {
        "required": False, "schema": image_session,
        "description": "Returned for an unkeyed request containing UUID images. Send this token on later image "
                       "requests to retain the same caller scope; absent on ordinary requests and keyed requests."}}
    reserved = {"authorization", "accept", "content-type", "x-api-key", "x-client-request-id",
                "x-session-conversations", "x-basalt-image-session", "x-basalt-auto-adapter"}
    session = [{"name": name, "in": "header", "schema": _STRING,
                "description": "Conversation identifier. Supply one session header or session_id."}
               for name in dict.fromkeys(h.lower() for h in session_headers) if name not in reserved]
    model_query = {"name": "model", "in": "query", "schema": _STRING}

    def operation(method, tag, op, summary, result, *, request=None, stream=None, errors=(), public=False,
                  images=False, live=False, params=(), optional=False):
        success = _json_response(summary, result) if result else {"description": summary, "content": {}}
        if stream:
            success["content"]["text/event-stream"] = _stream(*stream)
        responses = {"200": success}
        item = {"tags": [tag], "summary": summary, "operationId": op, "responses": responses}
        if public:
            item["security"] = []
        elif keyed:
            responses["401"] = _error(401)
        if not keyed and method == "get":
            responses["403"] = _error(403)
        if method == "post":
            item["requestBody"] = {"required": not optional, "content": {"application/json": {"schema": request}}}
            errors = (400, 403, 408, 413, 415, *errors)
        parameters = list(params)
        if images:
            parameters.append(image_session_parameter)
            parameters.append({"name": "X-Basalt-Auto-Adapter", "in": "header", "schema": {"const": "off"},
                               "description": "Disable automatic adapter selection for this request."})
            success["headers"] = dict(image_session_headers)
        if live:
            parameters.extend(session)
            parameters.extend([
                {"name": "x-client-request-id", "in": "header", "schema": _STRING,
                 "description": "Client identifier also accepted by answer_now."},
                {"name": "x-session-conversations", "in": "header", "schema": {"const": "1"},
                 "description": "Serialize turns of this session on one slot."}])
        if parameters:
            item["parameters"] = parameters
        responses.update({str(code): _error(code) for code in errors})
        if live:
            for response in responses.values():
                response.setdefault("headers", {})["X-Request-Id"] = {
                    "schema": _STRING, "description": "Once registered, use this id with POST /v1/answer_now."}
                response["headers"]["X-Basalt-Adapter"] = {"schema": _STRING, "description": "Selected adapter, if any."}
        return {method: item}

    def generate(tag, op, summary, request, result, event, description, *, images=False):
        return operation("post", tag, op, summary, _ref(result) if result else None, request=_ref(request),
                         stream=(event, description) if event else None, live=True, images=images,
                         errors=(404, 409, 429, 500, 503))

    def control(op, summary, request, result, errors=(), params=()):
        return operation("post", "Control", op, summary, result, request=_ref(request) if request else {"type": "object"},
                         optional=True, errors=errors, params=params)

    paths = {
        "/v1/chat/completions": generate(
            "Chat", "createChatCompletion", "one answer, streamed or not", "ChatRequest", "ChatCompletion",
            "ChatChunk", "Chat chunks, optional usage-only chunk, then [DONE].", images=True),
        "/v1/completions": generate(
            "Chat", "createCompletion", "continue a raw prompt", "CompletionRequest", "Completion",
            "CompletionChunk", "Text chunks, a final chunk with usage, then [DONE]."),
        "/v1/completions/stream": generate(
            "Chat", "createCompletionStream", "stream input into one session", "SessionRequest", "SessionResponse",
            "SessionEvent", "Default unless stream is false. Chunk text, chunk done, session done, then [DONE]."),
        "/v1/messages": generate(
            "Messages", "createMessage", "one answer, streamed or not", "MessagesRequest", "MessagesResponse",
            "MessagesEvent", "Named message_start, content block events, message_delta and message_stop or error.",
            images=True),
        "/v1/messages/count_tokens": operation(
            "post", "Messages", "countTokens", "the prompt's token count", _ref("CountTokensResponse"),
            request=_ref("CountTokensRequest"), images=True, params=session, errors=(404, 409, 429, 500, 503)),
        "/v1/responses": generate(
            "Responses", "createResponse", "one stateless response, streamed or not", "ResponsesRequest",
            "ResponseObject", "ResponseEvent", "Named response.* events end with response.completed, "
            "response.incomplete, response.failed or error. Optional `timings` appear beside `response` "
            "on response.completed or response.incomplete.", images=True),
        "/v1/models": operation("get", "Models", "listModels", "configured models including startup and failure states",
                                _ref("ModelList")),
        "/v1/models/{model}": operation(
            "get", "Models", "getModel", "one configured model by id and its status", _ref("Model"), errors=(404,),
            params=[{"name": "model", "in": "path", "required": True, "schema": _STRING}]),
        "/tokenize": operation("post", "Tokenization", "tokenize", "token ids for text", _ref("Tokens"),
                               request=_ref("TokenizeRequest"), errors=(404, 503)),
        "/detokenize": operation("post", "Tokenization", "detokenize", "text of token ids", _object(content=_STRING),
                                 request=_ref("DetokenizeRequest"), errors=(404, 503)),
        "/health": operation("get", "Server", "health", "server health", _ref("Health"), public=True, errors=(503,)),
        "/metrics": operation(
            "get", "Server", "metrics", "JSON metrics or Prometheus text by Accept or format", _ref("Metrics"),
            params=[model_query, {"name": "format", "in": "query", "schema": {"enum": ["prometheus"]}}],
            errors=(404, 503)),
        "/props": operation("get", "Server", "props", "llama.cpp server properties", _ref("Props"),
                            params=[model_query], errors=(404, 503)),
        "/slots": operation("get", "Server", "slots", "request slots", _ref("Slots"), errors=(503,)),
        "/status": operation("get", "Server", "status", "newest request state and rate", _ref("Status"), errors=(503,)),
        "/v1/status": operation("get", "Server", "v1Status", "models, queue and engine status", _ref("ServerStatus")),
        "/v1/load": control("loadModel", "load a model", "ControlRequest", _ref("ModelControl"), (404, 409, 429, 503)),
        "/v1/unload": control("unloadModel", "unload a model", "ControlRequest", _ref("ModelControl"), (404, 409, 503)),
        "/pause": control("pause", "pause admission until POST /wake", "PauseRequest", _ref("PauseStatus"), (503,)),
        "/v1/vram": control("setVramReserve", "resize the VRAM reserve", "VramRequest", _ref("VramStatus"), (503,)),
        "/v1/trace": control("traceDump", "dump the shown model's flight recorder", None, _object(path=_STRING),
                             (409, 503, 504)),
        "/v1/cache/clear": control("clearCache", "empty all loaded conversation caches", None, _ref("CacheStatus"),
                                   (409, 503, 504)),
        "/v1/answer_now": control("answerNow", "end thinking and answer", "AnswerNowRequest", _ref("AnswerNow"),
                                  (404, 409), session),
        "/api/extra/version": operation("get", "Compat", "koboldVersion", "KoboldCpp version",
                                        _object(result=_STRING, version=_STRING), public=True),
        "/api/v1/generate": generate("Compat", "koboldGenerate", "KoboldCpp generation", "KoboldRequest",
                                     "KoboldResponse", None, None),
        "/api/extra/generate/stream": generate(
            "Compat", "koboldGenerateStream", "KoboldCpp streamed generation", "KoboldRequest", None,
            "KoboldEvent", "Token events followed by the full text and finish_reason."),
        "/api/extra/tokencount": operation(
            "post", "Compat", "koboldTokenCount", "KoboldCpp token count", _object(results=_array(_object(value=_INTEGER))),
            request=_ref("KoboldCountRequest"), errors=(404, 503)),
        "/apply-template": operation(
            "post", "Compat", "applyTemplate", "render the chat template without generating", _object(prompt=_STRING),
            request=_ref("TemplateRequest"), params=session, errors=(404, 503)),
    }
    for name in ("sleep", "wake"):
        route = control(name, f"{name} the server or one model", name.title() + "Request", _ref("SleepStatus"),
                        (404, 409, 501, 503))
        for code in ("409", "501", "503"):
            response = route["post"]["responses"][code]
            response["content"]["application/json"]["schema"] = {"oneOf": [_ref("SleepStatus"), _ref("Error")]}
        paths["/" + name] = route
    paths["/health"]["get"]["responses"]["503"].update(_json_response("starting or loading", _ref("Health")))
    paths["/metrics"]["get"]["responses"]["200"]["content"]["text/plain"] = {"schema": _STRING}
    paths["/v1/vram"]["post"]["responses"]["202"] = _json_response("reserve change pending", _ref("VramStatus"))
    paths["/v1/completions/stream"]["post"]["requestBody"] = {
        "required": True,
        "description": "NDJSON. First send SessionRequest, then one SessionInput per line. The body may be chunked "
                       "or use Content-Length. End the body to finish input. An image needs token ids containing "
                       "the vision wrapper, one pad and any required closing marker immediately after it.",
        "content": {"application/x-ndjson": {
            "schema": _STRING, "example": '{"stream":false}\n{"prompt":"Hello"}\n',
            "x-first-line-schema": _ref("SessionRequest"), "x-next-line-schema": _ref("SessionInput")}}}
    return paths


def spec(version: str | None = None, *, keyed=False, one_name=True, session_headers=()) -> dict:
    """Describe the current server. The handler restricts the paths to its listener."""
    schemas = _schemas(one_name)
    # Template rendering defaults to the shown model even on a multi-model server.
    template_fields = ("model", "messages", "tools", "tool_choice", "response_format", "reasoning_effort",
                       "session_id", "thinking", "enable_thinking")
    schemas["TemplateRequest"] = {"type": "object", "required": ["messages"], "properties": {
        **{key: schemas["ChatRequest"]["properties"][key] for key in template_fields},
        "chat_template_kwargs": {"type": "object"}}}
    return {
        "openapi": OPENAPI,
        "info": {"title": "Basalt", "version": version or "0",
                 "summary": "a local inference engine for NVIDIA Blackwell: one OpenAI-shaped server, three APIs",
                 "license": {"name": "MIT"}},
        "servers": [{"url": "./"}],   # the document's own place: a proxy prefix keeps every API call under it
        "security": [{"bearerAuth": []}, {"apiKey": []}] if keyed else [],
        "tags": [{"name": t} for t in ("Chat", "Messages", "Responses", "Models", "Tokenization", "Server",
                                       "Control", "Compat")],
        "paths": _paths(keyed, session_headers),
        "components": {"schemas": schemas, "securitySchemes": {
            "bearerAuth": {"type": "http", "scheme": "bearer", "description": "`--api-key KEY`"},
            "apiKey": {"type": "apiKey", "in": "header", "name": "x-api-key", "description": "`--api-key KEY`"}}},
    }


_DOCS = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Basalt API — {title}</title>
{head}
</head>
<body>
<div id="{dom}"></div>
{tail}
</body>
</html>
"""


def docs_page(kind: str) -> str:
    """The /docs and /redoc pages: the UI from a CDN, the spec by a relative URL."""
    spec_url = f'location.pathname.endsWith("{kind}/") ? "../openapi.json" : "openapi.json"'
    if kind == "/docs":
        return _DOCS.format(
            title="Swagger UI",
            head='<link rel="stylesheet" href="https://unpkg.com/swagger-ui-dist@5.36.0/swagger-ui.css" '
                 'integrity="sha384-z/AtSaOHGn5MJ5auAHXUypohywlIWLBZo1jeGmhdpVIbCnFhxAH92cwdV41oyINc" '
                 'crossorigin="anonymous">',
            dom="swagger",
            tail='<script src="https://unpkg.com/swagger-ui-dist@5.36.0/swagger-ui-bundle.js" '
                 'integrity="sha384-fUpRgC19yPykTqzdrUbdAg8NTiu16NEKf9U12J+IJWCg8/1mEI8f2+PEIz60Wyd+" '
                 'crossorigin="anonymous"></script>\n'
                 f'<script>SwaggerUIBundle({{url: {spec_url}, dom_id: "#swagger"}});</script>')
    return _DOCS.format(
        title="ReDoc",
        head="",
        dom="redoc",
        tail='<script src="https://unpkg.com/redoc@2.5.4/bundles/redoc.standalone.js" '
             'integrity="sha384-w447zOpYfw/1Tv/5AK9NfHTlQIqE3RVR6KY62jCyy9zNDgO64cMwGGP1Fj0zJVf5" '
             'crossorigin="anonymous"></script>\n'
             f'<script>Redoc.init({spec_url}, {{scrollingLimit: 600}}, document.getElementById("redoc"));</script>')
