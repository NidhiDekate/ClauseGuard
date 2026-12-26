# llm.py
# One place that builds a chat model and falls back when the provider fails.
#
# This exists because the Reviewer took the whole app down. The classifier had a
# fallback and the Reviewer did not, and they run in the same request: a Groq
# daily-limit error inside reviewer_node crashed a document analysis that the
# classifier would have survived.
#
# A fallback that only covers some of the calls in a request is not a fallback.

import os
import threading
import time
from concurrent.futures import Future
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from functools import cache

from dotenv import load_dotenv

# before anything below reads a setting. every file that imports this one loads
# .env too, but only after the import, which is too late for FALLBACK_MODEL.
load_dotenv()

# The model for leases. Agreements have their own, because the new one is not tested on
# leases yet. evaluation/final_test.py looks at this name to know what a lease uses.
DEFAULT_MODEL = "google/gemini-3.6-flash"
DEFAULT_PROVIDER = "openrouter"

# Everything that is not a lease, and the check of what kind of document it is. Chosen
# in evaluation/reports/expert_check_second_g2_e88f11a13f20.json.
AGREEMENT_MODEL = "google/gemini-3.8-flash"

# The backup of the app, for all of it. It has its own key, so that it also works when
# the main key has no money left. It accepts no temperature.
BACKUP_MODEL = "anthropic/claude-sonnet-5.6"
BACKUP_PROVIDER = "openrouter_backup"
BACKUP_KEY = "OPENROUTER_BACKUP_API_KEY"

# The backup of the older API, src/agents/graph.py. The app does not use it.
# Set CLAUSEGUARD_FALLBACK="" to turn off every backup, also the one of the app. The
# evaluation scripts do that, or they would score one model under the name of another.
FALLBACK_MODEL = os.environ.get("CLAUSEGUARD_FALLBACK", "openai/gpt-oss-120b")
FALLBACK_PROVIDER = "groq"

MAX_OUTPUT_TOKENS = 2048

# How long one call to the main model may take. After that it counts as failed. A real run
# with 3 calls took 66 seconds, so 90 was too close.
MAIN_SECONDS = 180

# What a provider answers when there is no credit left, or a limit is reached.
REFUSED = {402, 403, 429}

# Sent with every OpenRouter call. "deny" means only providers that do not store the text
# and do not train on it. When there is none, the call fails like any other.
# To also ask for zero data retention, add "zdr": True next to "data_collection".
PROVIDERS = {"provider": {"data_collection": "deny"}}


class _Run:
    """What one run has learned about its models. Never shared between runs."""

    def __init__(self):
        # Circuit breaker. Without it, a provider that is down is rediscovered on
        # every single call: eight concern categories meant eight failed calls
        # before eight fallback calls. Once a model has failed, stop trying it.
        self.dead = {}  # {model: the kind of error}

        # The work that a backup model really did, so the UI can say so. A silent fallback is how the
        # deployed app ended up running the Reviewer and the classifier on the
        # SAME model, which is the exact thing docs/11 argues against, with
        # nothing on screen to say it had happened.
        self.fallbacks = []

        # The HTTP status of every call that failed. None is an error without one, like a timeout.
        self.failed = {"main": set(), "backup": set()}


# Both used to be module level, so every visitor shared them: one person's Groq
# failure changed another person's models, and starting a run erased the warning
# of a run still going.
_current_run = ContextVar("clauseguard_run", default=None)


@contextmanager
def fallback_run():
    """One document's analysis. Gives the list of fallbacks, filled in as they happen.

    Outside of this, every call stands alone and nothing is remembered. The
    evaluation scripts depend on that: remembering one failed call would send the
    rest of the clauses to another model and score it under the wrong name.
    """
    run = _Run()
    token = _current_run.set(run)
    try:
        yield run.fallbacks
    finally:
        _current_run.reset(token)


def in_this_run(fn):
    """Wrap fn for a thread pool. A new thread does not know which run it works for,
    so take the run of the thread calling this and set it around every call."""
    run = _current_run.get()

    def wrapped(*args):
        token = _current_run.set(run)
        try:
            return fn(*args)
        finally:
            _current_run.reset(token)
    return wrapped


def both_refused():
    """True when every failed call of this run was refused for a limit or for credit, by the
    main model and by the backup. A call that hangs or a provider that is down is not that."""
    run = _current_run.get()
    return run is not None and all(statuses and statuses <= REFUSED for statuses in run.failed.values())


def _asked_to_wait(error):
    """The seconds a provider asks for when a call is over its rate limit. None for
    any other error, and when it does not say."""
    if getattr(error, "status_code", None) != 429:
        return None
    try:
        return max(1.0, float(error.response.headers["retry-after"]))
    except (KeyError, ValueError):
        return None


class SlowBackup:
    """Lets the backup model finish a whole document, also when it is over its rate limit.

    It waits as long as the provider asks, and goes on. It stops when the time is up, or
    when the wait would not fit in it. As many calls at once as the caller makes: it used
    to be one at a time, for the small limit of Groq, and that is too slow for this model.

    The time starts when the backup is first needed, so a main model that hangs takes
    nothing from it. Make one for each document. It only ever touches backup calls.
    """

    def __init__(self, seconds):
        self.first_wait = Future()  # done as soon as it has to wait, for whoever tells the visitor
        self._seconds = seconds
        self._ends = None  # not known before start()
        self._lock = threading.Lock()

    def start(self):
        """Start the time. Only the first one counts."""
        with self._lock:
            if self._ends is None:
                self._ends = time.monotonic() + self._seconds

    def run(self, call):
        """call(seconds) makes the call and may take that long at most."""
        self.start()
        while True:
            left = self._ends - time.monotonic()
            if left <= 0:
                raise TimeoutError("no time left for the backup model")
            try:
                return call(left)
            except Exception as e:
                wait = _asked_to_wait(e)
                if wait is None or time.monotonic() + wait >= self._ends:
                    raise
            with self._lock:  # two threads can find out at the same moment
                if not self.first_wait.done():
                    self.first_wait.set_result(None)
            print(f"  [backup model is at its limit, waiting {wait:g}s]", flush=True)
            time.sleep(wait)


def app_backup():
    """The backup of the app, as arguments for invoke_with_fallback()."""
    there = FALLBACK_MODEL and os.environ.get(BACKUP_KEY, "").strip()
    return {"fallback_model": BACKUP_MODEL if there else "", "fallback_provider": BACKUP_PROVIDER}


@cache  # once for each start of the server, not for each click
def say_if_no_backup():
    if not app_backup()["fallback_model"]:
        why = f"{BACKUP_KEY} is not set" if FALLBACK_MODEL else "CLAUSEGUARD_FALLBACK is empty"
        print(f"  [there is no backup model: {why}]", flush=True)


def error_name(error):
    """An error for the server log: its type, and the HTTP status if there is one. Never its
    message. That can repeat a part of the document, the answer of the AI, or a key."""
    status = getattr(error, "status_code", None)
    return type(error).__name__ + (f" {status}" if isinstance(status, int) else "")


def main_model():
    """The first model, when a caller does not name one. That is the one for leases."""
    return os.environ.get("CLAUSEGUARD_MODEL", DEFAULT_MODEL)


def _require_key(name, provider):
    """Fail with a sentence that says what to do, not a bare KeyError.

    This matters on Streamlit Cloud specifically. Secrets set there are exposed
    as environment variables, so a missing one shows up at the first model call,
    deep inside a worker thread, as KeyError('OPENROUTER_API_KEY'). That is a
    hostile way to learn you forgot to paste a key.
    """
    key = os.environ.get(name)
    if not key:
        raise RuntimeError(
            f"{name} is not set, so the {provider} provider cannot start. "
            f"Locally: put it in .env. On Streamlit Cloud: Settings > Secrets, "
            f"as a top-level {name} = \"...\" entry."
        )
    return key


def build_model(model_name=None, provider=None, temperature=0, timeout=None):
    """Chat model on the given provider. Reads the environment when not told.
    timeout is in seconds. None is the default of both clients."""
    model_name = model_name or main_model()
    provider = provider or os.environ.get("CLAUSEGUARD_PROVIDER", DEFAULT_PROVIDER)

    if provider in ("openrouter", BACKUP_PROVIDER):
        from langchain_openai import ChatOpenAI
        backup = provider == BACKUP_PROVIDER
        return ChatOpenAI(
            model=model_name,
            temperature=None if backup else temperature,  # None sends none
            max_retries=0,
            base_url="https://openrouter.ai/api/v1",
            api_key=_require_key(BACKUP_KEY if backup else "OPENROUTER_API_KEY", provider),
            max_tokens=MAX_OUTPUT_TOKENS,
            timeout=timeout,
            extra_body=PROVIDERS,
        )

    if provider != "groq":
        raise ValueError(f"unknown provider {provider!r}, expected 'groq', 'openrouter' or {BACKUP_PROVIDER!r}")

    _require_key("GROQ_API_KEY", "groq")
    from langchain_groq import ChatGroq
    # max_retries=0 because the default client retries rate limits silently with
    # a sleep, which just looks like the app has frozen.
    return ChatGroq(model=model_name, temperature=temperature, max_retries=0,
                    max_tokens=MAX_OUTPUT_TOKENS, timeout=timeout)


def _with_providers(model):
    """The classifier of the older API builds its first model itself, without PROVIDERS."""
    if "openrouter.ai" in str(getattr(model, "openai_api_base", None)):
        return model.model_copy(update={"extra_body": PROVIDERS})
    return model


def _within(seconds, call):
    """call(), or a TimeoutError after this many seconds. None never stops it.

    The clients have a time limit too, but theirs starts again with every byte that comes
    in, so an answer that only drips would never reach it. A thread cannot be stopped from
    outside. So a call that hangs is left behind, and ends by the limit of the client.
    """
    if seconds is None:
        return call()
    done = Future()

    def work():
        try:
            done.set_result(call())
        except BaseException as e:
            done.set_exception(e)

    # a daemon, so that it never keeps the server from stopping
    threading.Thread(target=copy_context().run, args=(work,), daemon=True).start()
    return done.result(timeout=seconds)


def _log_call(step, paragraphs, seconds, result):
    """One line in the server log for one call. Only our own name of the step, numbers, and
    the type of an error. Never the payload or the reply, because those are the document."""
    count = "paragraphs not counted" if paragraphs is None else f"{paragraphs} paragraph{'s' * (paragraphs != 1)}"
    if isinstance(result, BaseException):
        end = f"failed: {error_name(result)}"
    else:
        usage = getattr(result, "usage_metadata", None) or {}
        thinking = (usage.get("output_token_details") or {}).get("reasoning")
        used = [n if isinstance(n, int) else "?" for n in (usage.get("input_tokens"), usage.get("output_tokens"), thinking)]
        # the provider counts the thinking as a part of what came out
        end = "tokens: {} in, {} out, {} of those for thinking".format(*used)
    # the line end is in the text, or two threads could end up on one line
    print(f"  [call: {step}, {count}, {seconds:.1f}s, {end}]\n", end="", flush=True)


def _logged(step, paragraphs, seconds, call, failed):
    """_within(), and a line in the log, also when the call fails. Then its status goes in failed."""
    start = time.monotonic()
    try:
        result = _within(seconds, call)
    except Exception as e:
        _log_call(step, paragraphs, time.monotonic() - start, e)
        failed.add(getattr(e, "status_code", None))
        raise
    _log_call(step, paragraphs, time.monotonic() - start, result)
    return result


def invoke_with_fallback(build_chain, payload, model_name=None, provider=None,
                         fallback_model=None, fallback_provider=None, label="", primary=None,
                         slow_backup=None, timeout=MAIN_SECONDS, paragraphs=None):
    """Run a chain, and on ANY provider-level failure rebuild it on the fallback
    model and run it once more.

    Deliberately broad: out of credit, rate limit, provider outage and auth all
    raise different exception types across three SDKs, and the point is that any
    provider failure degrades instead of breaking. The print is what stops that
    being silent.

    fallback_model: None is the one of the older API, and "" is no backup.

    timeout: seconds, for one call. None never stops it. With a slow_backup, that one
    decides how long the backup gets.

    primary: the first model, already built, for a caller that must not fall back
    when building it fails. Otherwise it is built here.

    slow_backup: a SlowBackup, for a caller that would rather wait for the backup
    model than lose the call. Without it the backup gets one try, right away.

    label and paragraphs: the name of the step and how many paragraphs are in this call,
    for the server log. Never words from the document.
    """
    run = _current_run.get() or _Run()  # outside a run, nothing outlives this call
    model_name = model_name or main_model()
    # the caller can name its own fallback. the Reviewer runs gpt-oss-120b, which
    # is the global fallback, so without this it would have no fallback at all
    # and a Groq daily limit would take the whole analysis down again.
    fb_model = FALLBACK_MODEL if fallback_model is None else fallback_model
    fb_provider = fallback_provider or FALLBACK_PROVIDER

    def one_try(seconds=timeout):
        chain = build_chain(build_model(fb_model, fb_provider, timeout=seconds))
        return _logged(f"{label or 'call'} on the backup", paragraphs, seconds, lambda: chain.invoke(payload),
                       run.failed["backup"])

    def run_backup():
        reply = slow_backup.run(one_try) if slow_backup else one_try()
        # only now, because a backup that failed too did no work
        if not any(f["wanted"] == model_name for f in run.fallbacks):
            run.fallbacks.append({"label": label or "call", "wanted": model_name,
                                  "used": fb_model, "error": run.dead[model_name]})
        return reply

    if model_name in run.dead and fb_model and model_name != fb_model:
        # already known to be down in this run. skip straight to the fallback
        # rather than paying for the failure again.
        return run_backup()

    try:
        model = build_model(model_name, provider, timeout=timeout) if primary is None else _with_providers(primary)
        chain = build_chain(model)
        return _logged(label or "call", paragraphs, timeout, lambda: chain.invoke(payload), run.failed["main"])
    except Exception as e:
        if not fb_model or model_name == fb_model:
            raise
        run.dead[model_name] = type(e).__name__
        print(f"  [{label or model_name} failed ({type(e).__name__}), "
              f"falling back to {fb_model}]", flush=True)
        return run_backup()


def ask_once(messages, label, most_tokens, most_seconds, paragraphs=None):
    """One small call of the app that is not about a lease. Returns the text of the reply,
    and raises when the model and its backup both fail."""
    backup = SlowBackup(2 * most_seconds)
    backup.start()  # already now, so the backup gets what the first one leaves of it
    reply = invoke_with_fallback(
        lambda model: model.model_copy(update={"max_tokens": most_tokens}), messages,
        model_name=AGREEMENT_MODEL, provider=DEFAULT_PROVIDER, label=label, timeout=most_seconds,
        slow_backup=backup, paragraphs=paragraphs, **app_backup())
    return str(reply.text)
