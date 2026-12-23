"""Muse account routing and native conversation reuse."""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field

from muse_sdk import MuseClient
from muse_sdk.errors import GatewayError
from jsonschema import ValidationError

from .protocol import RequestError, canonical, count, envelope, transcript_output, validate

log = logging.getLogger(__name__)


@dataclass(eq=False)
class Account:
    client: object
    condition: threading.Condition = field(default_factory=threading.Condition)
    active_turns: int = 0
    effort: tuple | None = None
    effort_checked: float = 0
    utilization: float | None = None
    quota_checked: float | None = None
    unavailable_until: float = 0
    turns: int = 0

    def refresh_quota(self):
        now = time.monotonic()
        if self.quota_checked is not None and now - self.quota_checked < 60:
            return
        self.quota_checked = now
        try:
            usage = self.client.quota_usage() or {}
            for key in ("percentage", "percentUsed", "percent_used", "usagePercentage"):
                value = usage.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    self.utilization = max(0, min(100, value))
                    break
            else:
                self.utilization = None
        except Exception:
            self.utilization = None

    @staticmethod
    def read_effort(config):
        reasoning = config["llm"]["reasoning"]
        return tuple(reasoning[key]["effort"] for key in ("root_agent", "subagent"))

    def ensure_effort(self, requested):
        now = time.monotonic()
        if self.effort is None or now - self.effort_checked >= 60:
            self.effort = self.read_effort(self.client.call_json("config.get"))
            self.effort_checked = now
        if requested is None or self.effort == (requested, requested):
            return
        self.effort = None
        patch = {"llm": {"reasoning": {key: {"effort": requested}
                for key in ("root_agent", "subagent")}}}
        response = self.client.call_json("config.update", body=patch)
        try:
            confirmed = self.read_effort(response)
        except (KeyError, TypeError):
            confirmed = self.read_effort(self.client.call_json("config.get"))
        if confirmed != (requested, requested):
            raise RequestError("Muse did not confirm the requested effort", 502)
        self.effort = confirmed
        self.effort_checked = now


    def enter(self, requested, wait=False):
        with self.condition:
            while self.active_turns and requested is not None and self.effort != (requested, requested):
                if not wait:
                    return False
                self.condition.wait()
            # Only an idle profile may refresh or change its configuration.
            if self.unavailable_until > time.monotonic():
                return False
            if not self.active_turns:
                try:
                    self.ensure_effort(requested)
                except GatewayError as exc:
                    if exc.status != 429:
                        raise
                    self.unavailable_until = time.monotonic() + 300
                    return False
            self.active_turns += 1
            return True

    def leave(self):
        with self.condition:
            self.active_turns -= 1
            self.condition.notify_all()


@dataclass
class Conversation:
    account: Account
    thread: object
    prefix: str
    items: tuple
    last_sequence: int | None
    submitted_tokens: int


def last_sequence(thread):
    messages = thread.history(50)
    return max((m.seq for m in messages if m.seq is not None and m.role in ("user", "assistant")),
               default=None)


class Gateway:
    def __init__(self, profiles, client_factory=MuseClient, timeout=900):
        self.accounts = []
        identities = set()
        for profile in profiles:
            client = client_factory(profile=profile)
            try:
                identity = client.vm_id
            except Exception:
                client.close()
                log.warning("A Muse profile could not connect")
                continue
            if identity in identities:
                client.close()
                continue
            identities.add(identity)
            self.accounts.append(Account(client))
        if not self.accounts:
            raise ValueError("At least one Muse profile is required")
        self.timeout = timeout
        self._lock = threading.Lock()
        self._sticky = {}
        self._conversations = {}

    def close(self):
        for account in self.accounts:
            with account.condition:
                account.condition.wait_for(lambda: not account.active_turns)
                account.client.close()

    def _pick(self, scope, excluded, requested):
        with self._lock:
            now = time.monotonic()
            available = [a for a in self.accounts if id(a) not in excluded and a.unavailable_until <= now]
            for a in available:
                a.refresh_quota()
            available = [a for a in available if a.utilization is None or a.utilization < 100]
            if not available:
                raise RequestError("No Muse account has available quota", 429)
            pinned = self._sticky.get(scope) if scope else None
            ordered = sorted(available, key=lambda a: (a.utilization if a.utilization is not None else 101, a.turns))
            if pinned in available:
                ordered.remove(pinned)
                ordered.insert(0, pinned)
            # Claim a free account while selection is serialized. If all
            # eligible profiles are busy, queue on the preferred account.
            selected = next((a for a in ordered if a.enter(requested)), None)
            acquired = selected is not None
            if not acquired:
                selected = next((a for a in ordered if a.unavailable_until <= time.monotonic()), None)
                if selected is None:
                    raise RequestError("No Muse account has available quota", 429)
            if scope:
                self._sticky[scope] = selected
            return selected, acquired

    def run(self, request, on_commentary=lambda _: None):
        scope = (request.api, request.session) if request.session else None
        excluded = set()
        while True:
            account, acquired = self._pick(scope, excluded, request.effort)
            if not acquired and not account.enter(request.effort, wait=True):
                excluded.add(id(account))
                continue
            try:
                if account.unavailable_until > time.monotonic():
                    excluded.add(id(account))
                    continue
                try:
                    return self._run_account(account, scope, request, on_commentary)
                except GatewayError as exc:
                    # Only an explicit refusal of a send may be retried on another
                    # account. Later ambiguous failures must surface to the caller.
                    if exc.status != 429:
                        raise
                    account.unavailable_until = time.monotonic() + 300
                    excluded.add(id(account))
                    if scope:
                        with self._lock:
                            self._conversations.pop(scope, None)
                            self._sticky.pop(scope, None)
            finally:
                account.leave()

    def _run_account(self, account, scope, request, on_commentary):
        with self._lock:
            previous = self._conversations.pop(scope, None) if scope else None
        prefix = request.prefix()
        items = tuple(canonical(item) for item in request.items)
        thread = None
        prompt = request.prompt()
        if (previous and previous.account is account and not request.images and not request.compact
                and previous.prefix == prefix and items[:len(previous.items)] == previous.items
                and len(items) > len(previous.items)):
            delta = request.prompt(request.items[len(previous.items):])
            if previous.submitted_tokens + count(delta) <= 120_000:
                try:
                    if last_sequence(previous.thread) == previous.last_sequence:
                        thread, prompt = previous.thread, delta
                except Exception:
                    pass
        if thread is None:
            thread = account.client.start_thread(title="Muse Gateway")
        submitted = count(prompt)
        read_prefix = previous.submitted_tokens if previous and thread is previous.thread else 0
        for attempt in range(2):
            handle = thread.turn(prompt, timeout=self.timeout, images=request.images)
            published = set()
            for event in handle.stream():
                if not request.compact and event.type == "message.completed" and not getattr(event, "push", False):
                    parsed = envelope(event.text)
                    if parsed and isinstance(parsed.get("commentary"), str):
                        update = parsed["commentary"]
                        if update and update not in published:
                            on_commentary(update)
                            published.add(update)
            result = handle.wait()
            if result.status != "completed":
                raise RequestError("Muse did not complete the native turn", 502)
            try:
                outcome = validate(result.final_response, request)
            except (ValueError, ValidationError, TypeError, AttributeError):
                if attempt:
                    raise RequestError("Muse did not return a valid caller action or explicit outcome", 502)
                thread = account.client.start_thread(title="Muse Gateway")
                # Keep the recent actual results, dropping only oversized old tool
                # output at record boundaries in the recovery transcript.
                recovery = list(request.items)
                for index, item in enumerate(recovery[:-12]):
                    if item.get("role") == "tool" and len(canonical(item)) > 16000:
                        recovery[index] = dict(item, output="[Earlier tool output omitted in recovery]")
                prompt = request.prompt(correction=True) if recovery == request.items else (
                    request.prompt(correction=True).split("[Caller transcript]\n", 1)[0]
                    + "[Caller transcript]\n" + canonical(recovery))
                submitted += count(prompt)
                read_prefix = 0
                continue
            if request.native_web_search:
                outcome.add_web_sources(getattr(result, "web_sources", []))
            account.turns += 1
            if scope:
                with self._lock:
                    self._sticky[scope] = account
                    if not request.images and not request.compact:
                        try:
                            seq = last_sequence(thread)
                        except Exception:
                            seq = None
                        if seq is not None:
                            self._conversations[scope] = Conversation(
                                account, thread, prefix, items + tuple(canonical(i) for i in
                                    transcript_output(outcome, request.api)), seq, read_prefix + submitted)
            # Native Muse does not expose exact per-turn billing tokens.
            return outcome, count(request.prompt()), count(result.final_response)
