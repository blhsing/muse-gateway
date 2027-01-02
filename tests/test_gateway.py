import json
import threading
import time
import unittest
import uuid
from muse_sdk import ReasoningEffort
from types import SimpleNamespace
from unittest.mock import patch
from urllib.request import Request as HttpRequest, urlopen

from muse_gateway.backend import Gateway
from muse_gateway.cli import claude_env
from muse_gateway.http import Server
from muse_gateway.protocol import normalize, validate, response_object, RequestError

EXEC = {"type": "custom", "name": "exec"}
TASK = {"model": "muse-spark-1.3", "input": "Inspect the disk", "tools": [EXEC],
        "reasoning": {"effort": "high"}, "prompt_cache_key": "test"}
# Generate the wire value instead of relying on nested JSON escape syntax.
ACTION = json.dumps({"commentary": "Checking the disk.", "tool_calls": [
    {"name": "exec", "arguments": {"input": 'text(await tools.exec_command({cmd: "Get-Location"}));'}}]})
FINAL = '{"outcome":"completed","final":"Actual result: example"}'


class FakeTurn:
    def __init__(self, text):
        self.text = text

    def stream(self):
        yield SimpleNamespace(type="message.completed", text=self.text, push=False)

    def wait(self):
        return SimpleNamespace(status="completed", final_response=self.text)


class FakeThread:
    def __init__(self, client):
        self.client = client
        self.messages = []

    def history(self, limit):
        return self.messages[-limit:]

    def turn(self, prompt, **kwargs):
        self.client.finish_when = kwargs.get("finish_when")
        self.client.prompts.append(prompt)
        if self.client.delay:
            time.sleep(self.client.delay)
        self.client.seen_efforts.append(self.client.effort)
        text = self.client.replies.pop(0)
        self.messages.append(SimpleNamespace(seq=len(self.messages) + 1, role="assistant"))
        return FakeTurn(text)


class FakeClient:
    def __init__(self, profile):
        self.vm_id = profile + str(uuid.uuid4())
        self.reasoning = ReasoningEffort(self)
        self.effort = "high"
        self.patches = []
        self.prompts = []
        self.replies = []
        self.seen_efforts = []
        self.threads = []
        self.usage = 10
        self.delay = 0

    def close(self):
        pass

    def quota_usage(self):
        return {"percentUsed": self.usage}

    def call_json(self, method, body=None):
        if method == "config.update":
            self.effort = body["llm"]["reasoning"]["root_agent"]["effort"]
            self.patches.append(self.effort)
        return {"llm": {"reasoning": {key: {"effort": self.effort}
                    for key in ("root_agent", "subagent")}}}

    def start_thread(self, title):
        thread = FakeThread(self)
        self.threads.append(thread)
        return thread


class GatewayTests(unittest.TestCase):
    def test_responses_thread_before_shared_session(self):
        def worker(thread):
            metadata = {"thread_id": thread, "session_id": "shared"}
            headers = {"x-codex-turn-metadata": json.dumps(metadata), "session_id": "shared"}
            return normalize(TASK, "responses", headers).session

        self.assertNotEqual(worker("first"), worker("second"))
        self.assertEqual(worker("first"), worker("first"))
        self.assertEqual(normalize(TASK, "responses", {"x-codex-turn-metadata": "invalid"}).session, "test")
        nested = dict(TASK, client_metadata={"x-codex-turn-metadata": {"thread_id": "first"}})
        self.assertEqual(normalize(nested, "responses").session, worker("first"))

    def gateway(self, *profiles):
        gateway = Gateway(profiles or ("one",), FakeClient)
        self.addCleanup(gateway.close)
        return gateway, gateway.accounts[0].client

    def test_read_only_warmup(self):
        gateway, client = self.gateway()
        account = gateway.accounts[0]
        with patch.object(client, "call_json", wraps=client.call_json) as call:
            account.warm()
            call.assert_called_once_with("config.get")
            self.assertFalse(client.patches)
            self.assertFalse(client.prompts)
            self.assertEqual(account.last_used, 0)
            account.utilization = 100
            account.warm()
            self.assertEqual(call.call_count, 1)
            account.utilization = 20
            call.side_effect = TimeoutError()
            account.warm()
            account.warm()
            self.assertEqual(call.call_count, 2)
        gateway.start_maintenance()
        gateway.close()
        self.assertFalse(any(t.is_alive() for t in gateway._warmers))

    def test_matching_effort_keeps_eligible_sticky_profile(self):
        gateway, _ = self.gateway("a", "b")
        a, b = gateway.accounts
        a.client.usage, b.client.usage = 45, 15
        a.client.effort = b.client.effort = "high"
        scope = ("responses", "sticky")
        gateway._sticky[scope] = a
        for _ in range(4):
            selected, lease = gateway._pick(scope, set(), "high")
            lease.release()
            self.assertIs(selected, a)
        self.assertFalse(a.client.patches or b.client.patches)

    def test_matching_effort_then_lru(self):
        gateway, first = self.gateway("a", "b", "c")
        a, b, c = gateway.accounts
        first.effort = "low"
        b.client.effort = "medium"
        c.client.usage = 80
        a.last_used, b.last_used, c.last_used = 2, 1, 3
        scope = ("responses", "test")
        gateway._sticky[scope] = a
        selected, lease = gateway._pick(scope, set(), "high")
        lease.release()
        self.assertIs(selected, c)
        self.assertFalse(any(x.client.patches for x in gateway.accounts))
        selected, lease = gateway._pick(scope, set(), "max")
        lease.release()
        self.assertIs(selected, b)
        self.assertEqual(b.client.patches, ["max"])

    def test_timing_is_opt_in(self):
        from muse_gateway.protocol import message_object
        gateway, client = self.gateway()
        for enabled in (False, True):
            client.replies[:] = [FINAL]
            req = normalize(dict(TASK, muse_timing=enabled), "responses")
            args = gateway.run(req)
            for build in (message_object, response_object):
                usage = build(req, *args)["usage"]
                self.assertEqual("muse_timing" in usage, enabled)
                if enabled:
                    self.assertEqual(usage["muse_timing"]["sends"], 1)
                    self.assertGreater(usage["muse_timing"]["total_ms"], 0)

    def test_native_search_and_citations(self):
        body = {"input": "Find the release", "tools": [{"type": "web_search"}, EXEC]}
        request = normalize(body, "responses")
        self.assertTrue(request.native_web_search)
        self.assertEqual([tool.name for tool in request.tools], ["exec"])
        self.assertIn("native web-search tool", request.prompt())
        outcome = validate(FINAL, request)
        url = "https://example.com/release"
        outcome.add_web_sources([url])
        part = response_object(request, outcome, 1, 1)["output"][0]["content"][0]
        self.assertIn(url, part["text"])
        citation = part["annotations"][0]
        self.assertEqual(part["text"][citation["start_index"]:citation["end_index"]], url)
        self.assertFalse(normalize(dict(body, tool_choice="none"), "responses").native_web_search)
        self.assertFalse(normalize(dict(body, tools=[{"type": "web_search", "external_web_access": False}]),
                                   "responses").native_web_search)
        search_only = normalize({"input": "Find it", "tools": [{"type": "web_search"}]}, "responses")
        with self.assertRaises(ValueError):
            validate("Searching now.", search_only)
        self.assertEqual(validate(FINAL, search_only).text, "Actual result: example")
        self.assertTrue(normalize({"messages": [{"role": "user", "content": "Find it"}],
                                  "tools": [{"type": "web_search_20250305", "name": "web_search"}]},
                                 "messages").native_web_search)

    def test_tool_free_inference_requires_a_final_outcome(self):
        for api, body in (("messages", {"messages": [{"role": "user", "content": "Classify"}]}),
                          ("responses", {"input": "Classify"})):
            with self.subTest(api=api):
                request = normalize(body, api)
                gateway, client = self.gateway()
                payload = '[{"action":"skip"}]'
                client.replies[:] = ["Checking now.", json.dumps(
                    {"outcome": "answered", "final": payload, "commentary": "Interim"})]
                updates = []
                result, _, _ = gateway.run(request, updates.append)
                self.assertFalse(client.finish_when("Checking now."))
                self.assertTrue(client.finish_when(FINAL))
                self.assertFalse(client.finish_when(ACTION))
                self.assertEqual(result.text, payload)
                self.assertFalse(result.commentary)
                self.assertEqual(updates, [])
                self.assertEqual(len(client.threads), 2)
                with self.assertRaises(ValueError):
                    validate(ACTION, request)

    def test_progress_and_malformed_tool_are_rejected(self):
        request = normalize(TASK, "responses")
        for text in ("I'll scan C: once.", '{"tool_calls":[{"name":"exec","arguments":{"input":"rg x"}]}',
                     '{"tool_calls":[{"name":"unknown","arguments":{}}]}'):
            with self.assertRaises(ValueError):
                validate(text, request)
        action = validate(ACTION, request)
        self.assertEqual(action.commentary, "Checking the disk.")
        self.assertEqual(len(action.calls), 1)

    def test_patch_with_missing_outer_call_brace(self):
        request = normalize(TASK, "responses")
        program = ("const patch = String.raw\x60*** Begin Patch\n*** Update File: demo.js\n@@\n-a\n+b\n"
                   "*** End Patch\x60;\ntext(await tools.apply_patch(patch));")
        broken = '{"tool_calls":[{"name":"exec","arguments":{"input":' + json.dumps(program) + '}]}'
        self.assertEqual(validate(broken, request).calls[0]["arguments"]["input"], program)
        for invalid in (broken + " extra", broken.replace("End Patch", "unfinished"),
                        broken.replace("exec", "unknown"), broken.replace("+b", "+${expression}")):
            with self.assertRaises(ValueError):
                validate(invalid, request)

    def test_codex_thread_message_starts_new_progress(self):
        resume = {"type": "function_call_output", "namespace": "codex_app", "name": "send_message_to_thread",
                  "output": "<codex_delegation><source_thread_id>abc</source_thread_id>"
                            "<input>Resume the edit</input></codex_delegation>"}
        body = dict(TASK, input=[{"role": "assistant", "phase": "commentary", "content": "Earlier"}, resume])
        request = normalize(body, "responses")
        self.assertEqual(request.prior_updates, [])
        self.assertIn("in your own words", request.prompt())
        self.assertEqual(request.items[-1]["role"], "delegation")
        resume["call_id"] = "paired"
        request = normalize(body, "responses")
        self.assertEqual(request.items[-1]["role"], "tool")
        self.assertIn("Before an edit or validation", request.prompt())
        self.assertNotIn("in your own words", request.prompt())

    def test_progress_follows_tools_without_repeating_the_diagnosis(self):
        gateway, client = self.gateway()
        finding = "I found that the draft uses a different key from the active account."
        def action(text):
            return json.dumps(dict(json.loads(ACTION), commentary=text))
        client.replies[:] = [action(finding + " I’ll read the test setup."),
                             action(finding + " I’ll check the sender mapping, then update the handler."),
                             action("I'll check the sender mapping!"), FINAL]
        body = dict(TASK, input=[{"role": "user", "content": "Find the issue"}])
        for index, expected in enumerate((finding + " I’ll read the test setup.",
                                          "I’ll check the sender mapping.", "")):
            seen = []
            request = normalize(body, "responses")
            outcome, _, _ = gateway.run(request, seen.append)
            self.assertEqual(seen, [expected] if expected else [])
            self.assertEqual(outcome.commentary, expected)
            wire = response_object(request, outcome, 1, 1)["output"]
            self.assertEqual(wire[-1]["type"], "custom_tool_call")
            self.assertEqual(len(wire), 1 + bool(expected))
            body["input"].extend(wire)
            body["input"].append({"type": "custom_tool_call_output", "call_id": outcome.calls[0]["id"],
                                  "output": "tool result " + str(index)})
        self.assertEqual(gateway.run(normalize(body, "responses"))[0].text, "Actual result: example")
        self.assertEqual(len(client.threads), 1)

    def test_new_user_turn_and_claude_tool_progress(self):
        from muse_gateway.backend import ProgressUpdates
        prior = "The build is still running."
        body = {"messages": [{"role": "user", "content": "Check the build"},
                             {"role": "assistant", "content": [{"type": "text", "text": prior},
                                {"type": "tool_use", "id": "b", "name": "read", "input": {}}]},
                             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "b",
                                                           "content": "waiting"}]}]}
        updates = ProgressUpdates(normalize(body, "messages").prior_updates)
        self.assertFalse(updates.take("The build is still running!"))
        self.assertEqual(updates.take("The image import started."), "The image import started.")
        self.assertTrue(updates.take("There are 3 failed tests."))
        self.assertTrue(updates.take("There are 2 failed tests."))
        summary = "### Email 1\n\n**Summary**\n- First point.\n- Second point."
        self.assertEqual(updates.take("**" + summary + "**"), summary)
        self.assertFalse(updates.take(summary))
        body["messages"].append({"role": "user", "content": "Check again"})
        self.assertEqual(normalize(body, "messages").prior_updates, [])

    def test_native_refusal_ends_turn_without_resubmitting(self):
        for reply in (
            "Sorry, I can\u2019t help you with this request right now. Is there anything else I can help you with?",
            "Sorry, I can't help you with this request at the moment. Is there anything else I can help you with?",
        ):
            gateway, client = self.gateway()
            client.replies[:] = [reply]
            request = normalize(TASK, "responses")
            outcome, _, _ = gateway.run(request)
            self.assertEqual(outcome.text, reply)
            self.assertFalse(outcome.calls)
            self.assertEqual(len(client.prompts), 1)
            with self.assertRaises(ValueError):
                validate(reply + " Checking.", request)

    def test_inspection_progress_and_markdown_secret(self):
        items = [{"role": "user", "content": "credential: \x60demo\x60 / \x60test-password\x60. Fix the bug."}]
        for n in range(3):
            items.extend([{"type": "custom_tool_call", "name": "exec", "call_id": str(n),
                           "input": "text(await tools.exec_command({cmd:'Get-Content file'}));"},
                          {"type": "custom_tool_call_output", "call_id": str(n), "output": "x"*75000}])
        request = normalize(dict(TASK, input=items), "responses")
        self.assertIn("3 consecutive completed inspection", request.prompt(items[-1:]))
        self.assertNotIn("test-password", request.prompt())
        self.assertIn("Fix the bug", request.prompt())
        self.assertNotIn("abbreviated", request.prompt())
        self.assertIn("x" * 75000, request.prompt())
        items.append({"role": "user", "content": "Next task"})
        self.assertNotIn("consecutive completed inspection", normalize(dict(TASK, input=items), "responses").prompt())

    def test_full_context_history_is_replayed_verbatim(self):
        items = [{"role": "user", "content": "Fix the bug."},
                 {"type": "custom_tool_call", "name": "exec", "call_id": "big",
                  "input": "text(await tools.exec_command({cmd:'Get-Content file'}));"},
                 {"type": "custom_tool_call_output", "call_id": "big",
                  "output": "begin-marker" + "y" * 1_000_000 + "end-marker"}]
        prompt = normalize(dict(TASK, input=items), "responses").prompt()
        self.assertIn("begin-marker" + "y" * 1_000_000 + "end-marker", prompt)
        self.assertNotIn("abbreviated", prompt)

    def test_recovery_bounds_recent_bulk_results(self):
        gateway, client = self.gateway()
        client.replies[:] = ["Checking.", ACTION]
        items = [{"role": "user", "content": "Inspect the disk"}]
        for key in ("one", "two"):
            items.extend([{"type": "custom_tool_call", "name": "exec", "call_id": key,
                           "input": "text(await tools.exec_command({cmd:'pwd'}));"},
                          {"type": "custom_tool_call_output", "call_id": key,
                           "output": [{"type": "input_text", "text": key + "start" + "x"*41000 + key + "end"}]}])
        gateway.run(normalize(dict(TASK, input=items), "responses"))
        original, retry = client.prompts
        self.assertIn(normalize(TASK, "responses").prefix(), retry)
        self.assertNotIn("in your own words", retry)
        self.assertIn("in your own words", normalize(TASK, "responses").prompt())
        self.assertGreater(len(original), 82000)
        self.assertLess(len(retry), 22000)
        for marker in ("onestart", "oneend", "twostart", "twoend", "Inspect the disk"):
            self.assertIn(marker, retry)

    def test_recovery_and_native_prefix_reuse(self):
        gateway, client = self.gateway()
        client.replies[:] = ["I'll inspect the disk.", ACTION, FINAL]
        request = normalize(TASK, "responses")
        outcome, _, _ = gateway.run(request)
        self.assertTrue(client.finish_when(ACTION))
        self.assertEqual(len(client.threads), 2)
        response = response_object(request, outcome, 1, 1)
        body = dict(TASK, input=[{"role": "user", "content": "Inspect the disk"},
                                 *response["output"], {"type": "custom_tool_call_output",
                                 "call_id": outcome.calls[0]["id"], "output": "example"}])
        final, _, _ = gateway.run(normalize(body, "responses"))
        self.assertIn("example", final.text)
        self.assertEqual(len(client.threads), 2)
        self.assertIn("example", client.prompts[-1])
        self.assertNotIn("Inspect the disk", client.prompts[-1])
        self.assertEqual(client.patches, [])

    def test_concurrent_effort_changes_are_serialized(self):
        gateway, client = self.gateway()
        client.delay = .05
        client.replies[:] = [FINAL, FINAL, FINAL]
        def run(effort):
            gateway.run(normalize(dict(TASK, reasoning={"effort": effort}), "responses"))
        a = threading.Thread(target=run, args=("low",))
        b = threading.Thread(target=run, args=("max",))
        a.start()
        time.sleep(.02)
        b.start()
        a.join()
        b.join()
        run("max")
        self.assertEqual(client.patches, ["low", "max"])
        self.assertEqual(client.seen_efforts, ["low", "max", "max"])

    def test_same_effort_turns_share_account_and_block_changes(self):
        gateway, client = self.gateway()
        coordinator = client.reasoning
        with coordinator.acquire("high"):
            with coordinator.acquire("high"):
                self.assertIsNone(coordinator.acquire("low", wait=False))
            self.assertIsNone(coordinator.acquire("low", wait=False))
            self.assertEqual(client.patches, [])
        with coordinator.acquire("low"):
            self.assertEqual(client.patches, ["low"])

    def test_busy_sticky_profile_uses_available_account(self):
        gateway, first = self.gateway("one", "two")
        second = gateway.accounts[1].client
        first.replies = [FINAL]
        second.replies = [FINAL]
        request = normalize(TASK, "responses")
        gateway.run(request)
        with first.reasoning.acquire("low"):
            result, _, _ = gateway.run(request)
        self.assertEqual(result.text, "Actual result: example")
        self.assertEqual(second.seen_efforts, ["high"])
        self.assertEqual(first.seen_efforts, ["high"])

    def test_exhausted_sticky_profile_rotates(self):
        gateway, first = self.gateway("one", "two")
        second = gateway.accounts[1].client
        first.replies = [FINAL]
        second.replies = [FINAL]
        request = normalize(TASK, "responses")
        # A monotonic clock can start close to zero on a freshly booted host.
        with patch("muse_gateway.backend.time.monotonic", return_value=1):
            gateway.run(request)
            self.assertEqual(gateway.accounts[0].utilization, 10)
            first.usage = 100
            gateway.accounts[0].quota_checked = None
            self.assertEqual(gateway.run(request)[0].text, "Actual result: example")
        self.assertEqual(len(second.threads), 1)

    def test_compaction_round_trip(self):
        request = normalize(dict(TASK, input=[{"role": "user", "content": "Task"},
                                               {"type": "compaction_trigger"}]), "responses")
        outcome = validate("Preserve the task", request)
        response = response_object(request, outcome, 1, 1, checkpoint_token="test")
        self.assertEqual(len(response["output"]), 1)
        item = response["output"][0]
        self.assertEqual(item["type"], "compaction")
        self.assertNotIn("Preserve the task", item["encrypted_content"])
        restored = normalize(dict(TASK, input=[item, {"role": "user", "content": "Continue"}]),
                             "responses", checkpoint_token="test")
        self.assertIn("Preserve the task", restored.prompt())

    def test_http_stream_dispatch_and_commentary_ids(self):
        gateway, client = self.gateway()
        client.replies = [ACTION, FINAL]
        with Server(("127.0.0.1", 0), "local-test", gateway) as server:
            runner = threading.Thread(target=server.serve_forever, daemon=True)
            runner.start()
            try:
                url = f"http://127.0.0.1:{server.server_address[1]}/v1/responses"
                req = HttpRequest(url, json.dumps(dict(TASK, stream=True)).encode(),
                                  {"Authorization": "Bearer local-test", "Content-Type": "application/json"})
                with urlopen(req) as response:
                    events = [json.loads(line[6:]) for line in response.read().decode().splitlines()
                              if line.startswith("data: ")]
                final = events[-1]["response"]["output"]
                done = [e["item"] for e in events if e["type"] == "response.output_item.done"]
                self.assertEqual(final, done)
                self.assertEqual([i["type"] for i in final], ["message", "custom_tool_call"])
            finally:
                server.shutdown()
                runner.join()

    def test_claude_picker_declares_muse_efforts(self):
        env = claude_env(8765, "test")
        for model in ("CUSTOM_MODEL_OPTION", "DEFAULT_OPUS_MODEL", "DEFAULT_SONNET_MODEL",
                      "DEFAULT_HAIKU_MODEL"):
            caps = env[f"ANTHROPIC_{model}_SUPPORTED_CAPABILITIES"]
            self.assertEqual(set(caps.split(",")), {"effort", "xhigh_effort", "max_effort"})

    def test_claude_messages_function_schema(self):
        body = {"model": "muse-spark-1.3", "messages": [{"role": "user", "content": "Read"}],
                "tools": [{"name": "Read", "input_schema": {"type": "object",
                          "properties": {"path": {"type": "string"}}, "required": ["path"]}}]}
        req = normalize(body, "messages")
        with self.assertRaises(Exception):
            validate('{"tool_calls":[{"name":"Read","arguments":{}}]}', req)
        outcome = validate('{"tool_calls":[{"name":"Read","arguments":{"path":"example"}}]}', req)
        self.assertEqual(outcome.calls[0]["arguments"]["path"], "example")


if __name__ == "__main__":
    unittest.main()
