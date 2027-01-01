"""Loopback HTTP server with Responses and Messages streaming APIs."""
from __future__ import annotations

import hmac
import json
import logging
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from .protocol import (CONTEXT, MODEL, RequestError, count, message_object,
                       normalize, response_object, uid)

log = logging.getLogger(__name__)


def _error(api, status, message):
    kind = "rate_limit_error" if status == 429 else (
        "invalid_request_error" if status < 500 else "api_error")
    result = {"error": {"type": kind, "message": message}}
    if api == "messages":
        result["type"] = "error"
    return result


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, fmt, *args):
        # Request paths can contain sensitive query parameters.
        pass

    def _authorized(self):
        provided = self.headers.get("Authorization", "").removeprefix("Bearer ")
        provided = provided or self.headers.get("x-api-key", "")
        return hmac.compare_digest(provided.encode(), self.server.token.encode())

    def _json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/health":
            return self._json(200, {"status": "ok"})
        if not self._authorized():
            return self._json(401, _error("responses", 401, "Invalid gateway token"))
        if path == "/v1/models":
            model = {"id": MODEL, "object": "model", "created": 0,
                     "owned_by": "muse", "type": "model",
                     "display_name": "Muse Spark 1.3", "created_at": "2026-01-01T00:00:00Z",
                     "context_window": CONTEXT}
            return self._json(200, {"object": "list", "data": [model],
                                    "has_more": False, "first_id": MODEL, "last_id": MODEL})
        return self._json(404, _error("responses", 404, "Unknown endpoint"))

    def do_POST(self):
        path = urlsplit(self.path).path
        api = "messages" if path.startswith("/v1/messages") else "responses"
        if not self._authorized():
            return self._json(401, _error(api, 401, "Invalid gateway token"))
        if path not in ("/v1/responses", "/v1/responses/compact", "/v1/messages", "/v1/messages/count_tokens"):
            return self._json(404, _error(api, 404, "Unknown endpoint"))
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0 or size > 32 * 1024 * 1024:
                raise RequestError("Request body is empty or too large", 413)
            body = json.loads(self.rfile.read(size))
            request = normalize(body, api, {k.lower(): v for k, v in self.headers.items()},
                                compact=path.endswith("/compact"), checkpoint_token=self.server.token)
        except RequestError as exc:
            return self._json(exc.status, _error(api, exc.status, str(exc)))
        except (KeyError, TypeError, ValueError, AttributeError):
            return self._json(400, _error(api, 400, "Invalid request body"))
        if path.endswith("/count_tokens"):
            return self._json(200, {"input_tokens": count(request.prompt())})
        if request.stream:
            return self._stream(request)
        try:
            outcome, inputs, outputs = self.server.gateway.run(request)
            encode = self._encoder(request)
            return self._json(200, encode(request, outcome, inputs, outputs))
        except RequestError as exc:
            return self._json(exc.status, _error(api, exc.status, str(exc)))
        except Exception as exc:
            log.warning("Muse request failed: %s", type(exc).__name__)
            return self._json(502, _error(api, 502, "Muse upstream request failed"))

    def _encoder(self, request):
        if request.api == "responses":
            return lambda *args: response_object(*args, checkpoint_token=self.server.token)
        return message_object

    def _stream(self, request):
        events = queue.Queue()
        def work():
            try:
                events.put(("done", self.server.gateway.run(request,
                           lambda text: events.put(("commentary", text)))))
            except RequestError as exc:
                events.put(("error", (exc.status, str(exc))))
            except Exception as exc:
                log.warning("Muse request failed: %s", type(exc).__name__)
                events.put(("error", (502, "Muse upstream request failed")))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        threading.Thread(target=work, daemon=True).start()
        sequence = 0
        def emit(kind, data):
            nonlocal sequence
            data = {"type": kind, **data}
            if request.api == "responses":
                data["sequence_number"] = sequence
                sequence += 1
            self.wfile.write(f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode())
            self.wfile.flush()
        encoder = self._encoder(request)
        from .protocol import Outcome
        response_id = uid("resp_" if request.api == "responses" else "msg_")
        base = encoder(request, Outcome(), count(request.prompt()), 0, response_id)
        index = 0
        published = []
        emitted_commentary = []
        try:
            if request.api == "responses":
                base.update(status="in_progress", output=[], usage=None)
                emit("response.created", {"response": base})
                emit("response.in_progress", {"response": base})
            else:
                base.update(content=[], stop_reason=None)
                emit("message_start", {"message": base})
            while True:
                try:
                    kind, data = events.get(timeout=5)
                except queue.Empty:
                    if request.api == "messages":
                        emit("ping", {})
                    else:
                        self.wfile.write(b": pending\n\n")
                        self.wfile.flush()
                    continue
                if kind == "commentary":
                    if data in published:
                        continue
                    published.append(data)
                    if request.api == "responses":
                        item = response_object(request, Outcome(commentary=data), 0, 0)["output"][0]
                        self._response_item(emit, item, index)
                        emitted_commentary.append(item)
                    else:
                        item = {"type": "text", "text": data}
                        self._message_block(emit, item, index)
                    index += 1
                    continue
                if kind == "error":
                    status, message = data
                    payload = _error(request.api, status, message)
                    if request.api == "responses":
                        failed = dict(base, status="failed", error={"code": payload["error"]["type"], "message": message})
                        emit("response.failed", {"response": failed})
                    else:
                        emit("error", payload)
                    return
                outcome, inputs, outputs = data
                final = encoder(request, outcome, inputs, outputs, response_id)
                if request.api == "responses":
                    if outcome.commentary in published:
                        final["output"].pop(0)
                    for item in final["output"]:
                        self._response_item(emit, item, index)
                        index += 1
                    final["output"] = emitted_commentary + final["output"]
                    emit("response.completed", {"response": final})
                else:
                    if outcome.commentary in published:
                        final["content"].pop(0)
                    for item in final["content"]:
                        self._message_block(emit, item, index)
                        index += 1
                    emit("message_delta", {"delta": {"stop_reason": final["stop_reason"], "stop_sequence": None},
                                           "usage": {"output_tokens": outputs, **outcome.timing_usage()}})
                    emit("message_stop", {})
                return
        except (BrokenPipeError, ConnectionResetError):
            # The native worker retains its account lease until it finishes.
            return

    def _response_item(self, emit, item, index):
        start = dict(item)
        kind = item["type"]
        if kind == "message":
            start.update(status="in_progress", content=[])
        elif kind == "function_call":
            start.update(status="in_progress", arguments="")
        elif kind == "custom_tool_call":
            start.update(status="in_progress", input="")
        emit("response.output_item.added", {"output_index": index, "item": start})
        common = {"item_id": item["id"], "output_index": index}
        if kind == "message":
            part = item["content"][0]
            emit("response.content_part.added", {**common, "content_index": 0,
                 "part": {"type": "output_text", "text": "", "annotations": []}})
            emit("response.output_text.delta", {**common, "content_index": 0, "delta": part["text"]})
            for annotation_index, annotation in enumerate(part.get("annotations", [])):
                emit("response.output_text.annotation.added", {**common, "content_index": 0,
                     "annotation_index": annotation_index, "annotation": annotation})
            emit("response.output_text.done", {**common, "content_index": 0, "text": part["text"]})
            emit("response.content_part.done", {**common, "content_index": 0, "part": part})
        elif kind in ("function_call", "custom_tool_call"):
            field = "arguments" if kind == "function_call" else "input"
            event = "function_call_arguments" if kind == "function_call" else "custom_tool_call_input"
            emit(f"response.{event}.delta", {**common, "delta": item[field]})
            emit(f"response.{event}.done", {**common, field: item[field]})
        emit("response.output_item.done", {"output_index": index, "item": item})
    @staticmethod
    def _message_block(emit, item, index):
        start = dict(item)
        if item["type"] == "text":
            start["text"] = ""
            delta = {"type": "text_delta", "text": item["text"]}
        else:
            start["input"] = {}
            delta = {"type": "input_json_delta", "partial_json": json.dumps(item["input"])}
        emit("content_block_start", {"index": index, "content_block": start})
        emit("content_block_delta", {"index": index, "delta": delta})
        emit("content_block_stop", {"index": index})


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, token, gateway):
        self.token = token
        self.gateway = gateway
        super().__init__(address, Handler)
