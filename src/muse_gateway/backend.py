"""Muse account routing and native conversation reuse."""
from __future__ import annotations

import hashlib
import logging
import re
import threading
import time
from dataclasses import dataclass

from muse_sdk import MuseClient
from muse_sdk.errors import GatewayError
from jsonschema import ValidationError

from .protocol import (PROMPT_TOKEN_BUDGET, RequestError, bounded_results, canonical, count,
                       envelope, transcript_output, validate)

log = logging.getLogger(__name__)


@dataclass(eq=False)
class Account:
    client: object
    utilization: float | None = None
    quota_checked: float | None = None
    unavailable_until: float = 0
    turns: int = 0
    last_used: float = 0
    warm_retry: float = 0

    def warm(self):
        if (max(self.warm_retry, self.unavailable_until) > time.monotonic()
                or (self.utilization is not None and self.utilization >= 100)):
            return
        try:
            # Native configuration only. Never reserve a turn or alter LRU order.
            self.client.reasoning.get()
        except Exception:
            self.warm_retry = time.monotonic() + 180
            log.debug("Muse configuration read deferred")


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

    def reserve(self, requested, wait=False, match_only=False):
        if self.unavailable_until > time.monotonic():
            return None
        try:
            return self.client.reasoning.acquire(requested, wait=wait, match_only=match_only)
        except GatewayError as exc:
            if exc.status != 429:
                raise
            self.unavailable_until = time.monotonic() + 300
            return None


@dataclass
class Conversation:
    account: Account
    thread: object
    prefix: str
    items: tuple
    last_sequence: int | None
    submitted_tokens: int
    commentary_hashes: tuple = ()


class ProgressUpdates:
    """Keep the novel parts of progress updates within one user turn."""

    def __init__(self, history, hashes=()):
        self.recent = list(hashes)
        self.sentences = []
        for previous in history:
            self.take(previous)

    def take(self, update):
        if not update or not update.strip():
            return ""
        if len(update) > 2000 or "://" in update or "```" in update:
            return update
        # Caller-required pre-tool text (for example a structured audit
        # summary emitted before a final tool call) travels in the
        # commentary field. Preserve its Markdown structure instead of
        # collapsing it into one progress sentence, and drop an outer
        # bold wrapper around the whole block.
        if "\n" in update.strip() and re.search(
                r"(?m)^\s*(?:#{1,6}\s|[-*]\s|\d+[.)]\s|\*\*[^*]+\*\*\s*$)", update):
            text = update.strip()
            while (len(text) > 4 and text.startswith("**") and text.endswith("**")
                    and "\n" in text[2:-2]
                    and not text[2:].lstrip().startswith("**")):
                text = text[2:-2].strip()
            normalized = " ".join(re.findall(r"[^\W_]+", text.lower()))
            digest = hashlib.sha256(normalized.encode()).hexdigest()
            if digest in self.recent:
                return ""
            self.recent.append(digest)
            self.recent = self.recent[-24:]
            return text
        fresh = []
        skipped_recap = False
        for sentence in re.split(r"(?<=[.!?。！？])\s+|[\r\n]+", update.strip()):
            if skipped_recap and re.match(r"^I(?:['’]ll| will) ", sentence, re.I):
                sentence = re.sub(r",\s+then\s+.+$", ".", sentence, flags=re.I)
            normalized = " ".join(re.findall(r"[^\W_]+", sentence.lower()))
            digest = hashlib.sha256(normalized.encode()).hexdigest()
            if not normalized:
                continue
            if digest in self.recent:
                skipped_recap = True
                continue
            words = set(normalized.split())
            # A single status change can be the point of a long update.
            status = {"failed", "passed", "succeeded", "blocked", "fixed", "finished",
                      "completed", "started", "no", "not", "now", "still", "ready"}
            literals = re.findall(r"`[^`]+`", sentence)
            if (len(words) >= 8 and not re.search(r"[0-9/\\]", sentence)
                    and any(len(old) >= 8 and literals == previous_literals
                            and not (words ^ old) & status
                            and len(words & old) >= .85 * max(len(words), len(old))
                            for old, previous_literals in self.sentences)):
                skipped_recap = True
                continue
            self.recent.append(digest)
            self.recent = self.recent[-24:]
            self.sentences.append((words, literals))
            fresh.append(sentence.strip())
        return " ".join(fresh)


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

        self._stop = threading.Event()
        self._warmers = []

    def start_maintenance(self):
        if self._warmers:
            return

        def maintain(account):
            while not self._stop.wait(60):
                account.warm()

        for account in self.accounts:
            worker = threading.Thread(target=maintain, args=(account,), daemon=True)
            worker.start()
            self._warmers.append(worker)

    def close(self):
        self._stop.set()
        for worker in self._warmers:
            worker.join()
        for account in self.accounts:
            account.client.reasoning.wait_idle()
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
            selected, lease = None, None
            if requested:
                for account in ordered:
                    lease = account.reserve(requested, match_only=True)
                    if lease is not None:
                        selected = account
                        break
                # Stable ordering keeps the configured preference for equal ages.
                ordered.sort(key=lambda a: a.last_used)
            if selected is None:
                for account in ordered:
                    lease = account.reserve(requested)
                    if lease is not None:
                        selected = account
                        break
            if selected is not None:
                selected.last_used = time.perf_counter()
            if selected is None:
                selected = next((a for a in ordered if a.unavailable_until <= time.monotonic()), None)
                if selected is None:
                    raise RequestError("No Muse account has available quota", 429)
            if scope:
                self._sticky[scope] = selected
            return selected, lease

    def run(self, request, on_commentary=lambda _: None):
        scope = (request.api, request.session) if request.session else None
        excluded = set()
        started = time.perf_counter()
        timing = dict(effort_ms=0, session_ms=0, history_ms=0, send_ack_ms=0,
                      upstream_wait_ms=0, history_calls=0, done_signals=0, attempts=0, sends=0)
        while True:
            picked = time.perf_counter()
            timing["attempts"] += 1
            account, lease = self._pick(scope, excluded, request.effort)
            if lease is None:
                lease = account.reserve(request.effort, wait=True)
                if lease is not None:
                    with self._lock:
                        account.last_used = time.perf_counter()
                if lease is None:
                    timing["effort_ms"] += (time.perf_counter() - picked) * 1000
                    excluded.add(id(account))
                    continue
            try:
                if account.unavailable_until > time.monotonic():
                    excluded.add(id(account))
                    continue
                try:
                    timing["effort_ms"] += (time.perf_counter() - picked) * 1000
                    result = self._run_account(account, scope, request, on_commentary, timing)
                    if request.muse_timing:
                        elapsed = (time.perf_counter() - started) * 1000
                        timing["other_ms"] = elapsed - sum(v for k, v in timing.items() if k.endswith("_ms"))
                        timing["total_ms"] = elapsed
                        result[0].timing = {k: round(v, 2) for k, v in timing.items()}
                    return result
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
                lease.release()

    def _load_context(self, thread, prompt, timing):
        # Upstream rejects one message somewhere between 650k and 700k
        # characters, and splitting into text items in that message does
        # not help (verified live 2027-01-02). Load large prompts as
        # sequential messages in the same native session so the context
        # accumulates server-side before the final part asks for the reply.
        if len(prompt) <= 500_000:
            return prompt
        chunks = [prompt[i:i + 500_000] for i in range(0, len(prompt), 500_000)]
        for index, chunk in enumerate(chunks[:-1], 1):
            timing["sends"] += 1
            ack = f"CONTEXT_PART_{index}_RECEIVED"
            part = (f"[Context loading part {index} of {len(chunks)}. The following is a fragment "
                    "of a larger prompt that will be completed in later parts. Do not act on it, "
                    "do not call tools, and do not answer any request inside it yet. "
                    f"Reply with exactly {ack} and nothing else.]\n\n{chunk}\n\n"
                    f"[End of context part {index} of {len(chunks)}. "
                    f"Reply with exactly {ack} and nothing else.]")
            result = thread.turn(part, timeout=self.timeout,
                                 finish_when=lambda text, a=ack: a in text).wait()
            if ack not in result.final_response:
                raise RequestError("Muse did not acknowledge context part "
                                   f"{index} of {len(chunks)}", 502)
        return (f"[Final context part {len(chunks)} of {len(chunks)}. The preceding parts and "
                "this fragment concatenate, in order, to form the complete prompt. Now follow "
                "the complete prompt and produce the required next action or final "
                f"answer.]\n\n{chunks[-1]}")

    def _run_account(self, account, scope, request, on_commentary, timing):
        def sequence(thread):
            start = time.perf_counter()
            try:
                return last_sequence(thread)
            finally:
                timing["history_calls"] += 1
                timing["history_ms"] += (time.perf_counter() - start) * 1000

        def new_thread():
            start = time.perf_counter()
            thread = account.client.start_thread(title="Muse Gateway")
            timing["session_ms"] += (time.perf_counter() - start) * 1000
            return thread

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
            if previous.submitted_tokens + count(delta) <= PROMPT_TOKEN_BUDGET:
                try:
                    if sequence(previous.thread) == previous.last_sequence:
                        thread, prompt = previous.thread, delta
                except Exception:
                    pass
        if thread is None:
            thread = new_thread()
        submitted = count(prompt)
        read_prefix = previous.submitted_tokens if previous and thread is previous.thread else 0
        continuing = (previous and previous.prefix == prefix
                      and items[:len(previous.items)] == previous.items
                      and all(i["role"] not in ("user", "delegation") for i in request.items[len(previous.items):]))
        updates = ProgressUpdates(request.prior_updates, previous.commentary_hashes if continuing else ())
        published = {}

        def validated(text):
            try:
                validate(text, request)
                return True
            except (ValueError, ValidationError, TypeError, AttributeError):
                return False

        # Web sources can arrive after the text. Never treat an arbitrary
        # completed message as terminal just to reduce latency.
        finish = None if request.native_web_search or request.compact else validated
        for attempt in range(2):
            start = time.perf_counter()
            prompt = self._load_context(thread, prompt, timing)
            timing["sends"] += 1
            handle = thread.turn(prompt, timeout=self.timeout, images=request.images,
                                 finish_when=finish)
            for event in handle.stream():
                if (not request.compact and not request.final_only and event.type == "message.completed"
                        and not getattr(event, "push", False)):
                    parsed = envelope(event.text)
                    if parsed and isinstance(parsed.get("commentary"), str):
                        update = parsed["commentary"]
                        if update and update not in published:
                            published[update] = updates.take(update)
                            if published[update]:
                                on_commentary(published[update])
            result = handle.wait()
            stages = getattr(handle, "timings", {})
            elapsed = (time.perf_counter() - start) * 1000
            timing["upstream_wait_ms"] += elapsed - sum(v for k, v in stages.items() if k.endswith("_ms"))
            for key, value in stages.items():
                timing[key] += value
            if result.status != "completed":
                raise RequestError("Muse did not complete the native turn", 502)
            try:
                outcome = validate(result.final_response, request)
            except (ValueError, ValidationError, TypeError, AttributeError):
                if attempt:
                    raise RequestError("Muse did not return a valid caller action or explicit outcome", 502)
                thread = new_thread()
                # Bound even the newest command batches on a rejected turn.
                # Keep the original transcript intact for normal prefix matching.
                recovery = bounded_results(request.items)
                prompt = request.prompt(recovery, correction=True)
                submitted += count(prompt)
                read_prefix = 0
                continue
            if outcome.commentary:
                raw = outcome.commentary
                outcome.commentary = published[raw] if raw in published else updates.take(raw)
            if request.native_web_search:
                outcome.add_web_sources(getattr(result, "web_sources", []))
            account.turns += 1
            if scope:
                with self._lock:
                    self._sticky[scope] = account
                    if not request.images and not request.compact:
                        try:
                            seq = sequence(thread)
                        except Exception:
                            seq = None
                        if seq is not None:
                            self._conversations[scope] = Conversation(
                                account, thread, prefix, items + tuple(canonical(i) for i in
                                    transcript_output(outcome, request.api)), seq, read_prefix + submitted,
                                tuple(updates.recent))
            # Native Muse does not expose exact per-turn billing tokens.
            return outcome, count(request.prompt()), count(result.final_response)
