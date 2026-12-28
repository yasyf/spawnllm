from __future__ import annotations

import importlib
import json
import subprocess
import time
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from click.testing import CliRunner

from spawnllm import (
    JEV,
    OPENAI,
    Binary,
    BinaryAnswer,
    DecideError,
    DecideKeyMissing,
    Label,
    LabelAnswer,
    Refused,
    Score,
    ScoreAnswer,
    decide,
    decide_sync,
)
from spawnllm.cli import main

if TYPE_CHECKING:
    from collections.abc import Callable

module = importlib.import_module("spawnllm.decide")

STATE = "Help! Our nightly release has been failing for 3 days and customers are blocked. Please roll it back now."
QUESTIONS = {
    "is_rollback_request": Binary("Does the message ask to roll back a release?"),
    "action": Label(
        "Which release action does the message ask for?",
        {"none": "No release action", "release": "Ship a new release", "rollback": "Roll back a release"},
    ),
    "urgency": Score(
        "How urgent is the message?", {"Not urgent": None, "Somewhat urgent": None, "Blocking, needs action now": None}
    ),
}
JEV_RECORDED = {
    "model": "jev-1.13.0",
    "answers": {
        "is_rollback_request": {"type": "noul", "noul": 0.99},
        "action": {
            "type": "choice",
            "choice": "rollback",
            "confidence": 1.0,
            "probabilities": {"release": 0.0, "rollback": 1.0, "none": 0.0},
        },
        "urgency": {
            "type": "score",
            "score": 2.0,
            "confidence": 1.0,
            "legend": {"0": "Not urgent", "1": "Somewhat urgent", "2": "Blocking, needs action now"},
            "probabilities": {"0": 0.0, "1": 0.0, "2": 1.0},
        },
    },
    "usage": {"input_tokens": 414, "output_tokens": 73},
}
OPENAI_REFUSAL = {
    "model": "gpt-6-luna",
    "answers": [
        {"type": "refusal", "name": "is_rollback_request"},
        {
            "type": "choice",
            "name": "action",
            "choice": "none",
            "confidence": 0.7,
            "probabilities": [
                {"value": "rollback", "probability": 0.1},
                {"value": "none", "probability": 0.8},
                {"value": "release", "probability": 0.1},
            ],
        },
        {
            "type": "score",
            "name": "urgency",
            "score": 0.9,
            "confidence": 0.2,
            "probabilities": [
                {"value": 2, "label": "Blocking, needs action now", "probability": 0.2},
                {"value": 0, "label": "Not urgent", "probability": 0.3},
                {"value": 1, "label": "Somewhat urgent", "probability": 0.5},
            ],
        },
    ],
    "usage": {"input_tokens": 419},
}

type Reply = httpx.Response | httpx.TransportError


@pytest.fixture(autouse=True)
def fresh_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "KEYS", {})


def serve(monkeypatch: pytest.MonkeyPatch, *replies: Reply) -> list[httpx.Request]:
    seen: list[httpx.Request] = []
    pending = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        match pending.pop(0):
            case httpx.TransportError() as error:
                raise error
            case httpx.Response() as response:
                return response

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(module, "sync_client", lambda: httpx.Client(transport=transport))
    return seen


def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []
    monkeypatch.setattr(module.time, "sleep", slept.append)
    return slept


def test_jev_round_trip_sends_the_planned_request_and_orders_answers_as_declared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = serve(monkeypatch, httpx.Response(200, json=JEV_RECORDED))

    decision = decide_sync(STATE, QUESTIONS, api_key="test-key")

    assert str(seen[0].url) == "https://api.typesafe.ai/v1/systemone"
    assert seen[0].headers["authorization"] == "Bearer test-key"
    body = json.loads(seen[0].content)
    assert body["model"] == "jev-1.13.0"
    assert list(body["questions"]["action"]["criteria"]) == ["none", "release", "rollback"]
    assert decision.model == "jev-1.13.0"
    assert decision.input_tokens == 414
    assert list(decision.answers) == ["is_rollback_request", "action", "urgency"]
    assert decision.answers["is_rollback_request"] == BinaryAnswer(p_yes=0.99, confidence=0.98)
    assert decision.answers["action"] == LabelAnswer(
        choice="rollback", probabilities={"none": 0.0, "release": 0.0, "rollback": 1.0}, confidence=1.0
    )
    match decision.answers["action"]:
        case LabelAnswer(probabilities=probabilities):
            assert list(probabilities) == ["none", "release", "rollback"]
    assert decision.answers["urgency"] == ScoreAnswer(
        score=2.0,
        probabilities={"Not urgent": 0.0, "Somewhat urgent": 0.0, "Blocking, needs action now": 1.0},
        confidence=1.0,
    )
    assert decision.latency_ms > 0


def test_typesafe_base_url_sends_jev_through_the_gateway_with_the_placeholder_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TYPESAFE_BASE_URL", "https://gateway.test/v1/gateway/typesafe/conn")
    monkeypatch.setenv("TYPESAFE_API_KEY", "sprites")
    seen = serve(monkeypatch, httpx.Response(200, json=JEV_RECORDED))

    decide_sync(STATE, QUESTIONS)

    assert str(seen[0].url) == "https://gateway.test/v1/gateway/typesafe/conn/v1/systemone"
    assert seen[0].headers["authorization"] == "Bearer sprites"


def test_typesafe_base_url_leaves_openai_decisions_on_openai(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TYPESAFE_BASE_URL", "https://gateway.test/v1/gateway/typesafe/conn")
    seen = serve(monkeypatch, httpx.Response(200, json=OPENAI_REFUSAL))

    decide_sync(STATE, QUESTIONS, provider=OPENAI, api_key="test-key")

    assert str(seen[0].url) == "https://api.openai.com/v1/decisions"


def test_openai_refusal_comes_back_beside_the_other_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = serve(monkeypatch, httpx.Response(200, json=OPENAI_REFUSAL))

    decision = decide_sync({"message": STATE}, QUESTIONS, provider=OPENAI, api_key="test-key")

    body = json.loads(seen[0].content)
    assert str(seen[0].url) == "https://api.openai.com/v1/decisions"
    assert body["input"] == json.dumps({"message": STATE}, separators=(",", ":"))
    assert [question["name"] for question in body["questions"]] == ["is_rollback_request", "action", "urgency"]
    assert decision.answers["is_rollback_request"] == Refused()
    assert decision.answers["action"] == LabelAnswer(
        choice="none", probabilities={"none": 0.8, "release": 0.1, "rollback": 0.1}, confidence=0.7
    )
    assert decision.answers["urgency"] == ScoreAnswer(
        score=0.9,
        probabilities={"Not urgent": 0.3, "Somewhat urgent": 0.5, "Blocking, needs action now": 0.2},
        confidence=0.2,
    )


@pytest.mark.parametrize(
    ("first", "slept"),
    [
        pytest.param(httpx.Response(529, text="overloaded"), [0.5], id="529-backs-off"),
        pytest.param(httpx.Response(429, headers={"retry-after-ms": "250"}), [0.25], id="429-honors-retry-after-ms"),
        pytest.param(httpx.ConnectError("reset"), [0.5], id="lost-connection-retries"),
        pytest.param(httpx.ConnectTimeout("handshake timed out"), [0.5], id="connect-timeout-retries"),
    ],
)
def test_transient_failures_retry_inside_the_deadline(
    monkeypatch: pytest.MonkeyPatch, first: Reply, slept: list[float]
) -> None:
    serve(monkeypatch, first, httpx.Response(200, json=JEV_RECORDED))
    recorded = sleeps(monkeypatch)

    decision = decide_sync(STATE, QUESTIONS, api_key="test-key")

    assert recorded == slept
    assert decision.answers["action"] == LabelAnswer(
        choice="rollback", probabilities={"none": 0.0, "release": 0.0, "rollback": 1.0}, confidence=1.0
    )


def drive(
    monkeypatch: pytest.MonkeyPatch, *outcomes: tuple[float | None, Reply]
) -> tuple[list[float], list[httpx.Timeout], list[float]]:
    now = [0.0]
    slept: list[float] = []
    timeouts: list[httpx.Timeout] = []
    pending = list(outcomes)

    class Clock:
        def monotonic(self) -> float:
            return now[0]

        def sleep(self, seconds: float) -> None:
            slept.append(seconds)
            now[0] += seconds

    class Client:
        def post(self, url: str, *, headers: dict[str, str], json: Any, timeout: httpx.Timeout) -> httpx.Response:
            timeouts.append(timeout)
            elapsed, reply = pending.pop(0)
            assert timeout.connect is not None
            now[0] += timeout.connect if elapsed is None else elapsed
            match reply:
                case httpx.TransportError() as error:
                    raise error
                case httpx.Response() as response:
                    return response

    monkeypatch.setattr(module, "time", Clock())
    monkeypatch.setattr(module, "sync_client", Client)
    return now, timeouts, slept


def test_connect_timeout_bounds_connect_and_retries_within_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    now, timeouts, slept = drive(
        monkeypatch,
        (None, httpx.ConnectTimeout("handshake timed out")),
        (0.25, httpx.Response(200, json=JEV_RECORDED)),
    )

    decision = decide_sync(STATE, QUESTIONS, api_key="test-key", timeout=5.0)

    assert timeouts == [httpx.Timeout(5.0, connect=1.5), httpx.Timeout(3.0, connect=1.5)]
    assert slept == [0.5]
    assert now == [2.25]
    assert decision.answers["is_rollback_request"] == BinaryAnswer(p_yes=0.99, confidence=0.98)
    assert decision.latency_ms == 250.0


@pytest.mark.parametrize(
    ("timeout", "expected_timeouts", "expected_slept", "expected_now"),
    [
        pytest.param(
            5.0,
            [httpx.Timeout(5.0, connect=1.5), httpx.Timeout(3.0, connect=1.5), httpx.Timeout(0.5, connect=0.5)],
            [0.5, 1.0],
            5.0,
            id="fills-total-budget",
        ),
        pytest.param(2.0, [httpx.Timeout(2.0, connect=1.5)], [], 1.5, id="stops-when-backoff-misses-deadline"),
    ],
)
def test_connect_timeouts_exhaust_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
    timeout: float,
    expected_timeouts: list[httpx.Timeout],
    expected_slept: list[float],
    expected_now: float,
) -> None:
    now, timeouts, slept = drive(
        monkeypatch, *((None, httpx.ConnectTimeout("handshake timed out")) for _ in expected_timeouts)
    )

    with pytest.raises(TimeoutError, match=f"no jev decision within {timeout:g}s"):
        decide_sync(STATE, QUESTIONS, api_key="test-key", timeout=timeout)

    assert timeouts == expected_timeouts
    assert slept == expected_slept
    assert now == [expected_now]


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(httpx.ReadTimeout("read timed out"), id="read-timeout"),
        pytest.param(httpx.WriteTimeout("write timed out"), id="write-timeout"),
    ],
)
def test_non_connect_timeouts_do_not_retry(monkeypatch: pytest.MonkeyPatch, error: httpx.TimeoutException) -> None:
    now, timeouts, slept = drive(monkeypatch, (0.5, error))

    with pytest.raises(TimeoutError, match="no jev decision within 5s"):
        decide_sync(STATE, QUESTIONS, api_key="test-key", timeout=5.0)

    assert timeouts == [httpx.Timeout(5.0, connect=1.5)]
    assert slept == []
    assert now == [0.5]


def test_a_retry_that_would_outlast_the_deadline_raises_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    serve(monkeypatch, httpx.Response(429, headers={"retry-after": "30"}))
    recorded = sleeps(monkeypatch)

    with pytest.raises(TimeoutError, match="the last try got HTTP 429"):
        decide_sync(STATE, QUESTIONS, api_key="test-key", timeout=2.0)
    assert recorded == []


def test_a_rejected_request_raises_decide_error_without_retrying(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = serve(monkeypatch, httpx.Response(401, text="Incorrect API key provided"))

    with pytest.raises(DecideError) as raised:
        decide_sync(STATE, QUESTIONS, provider=OPENAI, api_key="bad")

    assert (raised.value.status, raised.value.message) == (401, "Incorrect API key provided")
    assert len(seen) == 1


def test_an_invalid_question_set_fails_before_any_request(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = serve(monkeypatch)

    with pytest.raises(ValueError, match="a label question takes 2 to 255 options"):
        decide_sync(STATE, {"only": Label("Which?", {"one": None})}, api_key="test-key")
    assert seen == []


async def test_async_decide_shares_the_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    serve(monkeypatch, httpx.Response(503), httpx.Response(200, json=JEV_RECORDED))
    recorded = sleeps(monkeypatch)

    decision = await decide(STATE, QUESTIONS, api_key="test-key")

    assert recorded == [0.5]
    assert decision.answers["is_rollback_request"] == BinaryAnswer(p_yes=0.99, confidence=0.98)


def test_an_answer_that_arrives_after_the_deadline_raises_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    def slow(request: httpx.Request) -> httpx.Response:
        time.sleep(0.15)
        return httpx.Response(200, json=JEV_RECORDED)

    transport = httpx.MockTransport(slow)
    monkeypatch.setattr(module, "sync_client", lambda: httpx.Client(transport=transport))

    with pytest.raises(TimeoutError, match="no jev decision within 0.05s"):
        decide_sync(STATE, QUESTIONS, api_key="test-key", timeout=0.05)


def test_a_stalled_keychain_read_counts_against_the_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.setattr(module.sys, "platform", "darwin")

    def stalled(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(module.subprocess, "run", stalled)

    with pytest.raises(TimeoutError, match="outlasted 0.5s"):
        decide_sync(STATE, QUESTIONS, timeout=0.5)


def security(monkeypatch: pytest.MonkeyPatch, returncode: int, stdout: str = "") -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    real: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run

    def fake(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if argv[0] != "security":
            return real(argv, **kwargs)
        calls.append({"argv": argv} | kwargs)
        return subprocess.CompletedProcess(argv, returncode, stdout, "")

    monkeypatch.setattr(module.subprocess, "run", fake)
    return calls


def test_the_environment_variable_outranks_the_keychain(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TYPESAFE_API_KEY", "from-env")
    calls = security(monkeypatch, 0, "from-keychain\n")

    assert module.api_key(JEV) == "from-env"
    assert calls == []


def test_the_keychain_answers_when_the_variable_is_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(module.sys, "platform", "darwin")
    calls = security(monkeypatch, 0, "from-keychain\n")

    assert module.api_key(OPENAI) == "from-keychain"
    assert calls[0]["argv"] == [
        "security",
        "find-generic-password",
        "-s",
        "spawnllm-openai-api-key",
        "-a",
        "openai",
        "-w",
    ]


def test_no_key_anywhere_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.setattr(module.sys, "platform", "darwin")
    security(monkeypatch, 44)

    with pytest.raises(DecideKeyMissing, match="spawnllm key set jev"):
        module.api_key(JEV)


def test_key_set_writes_the_keychain_over_stdin_only(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = security(monkeypatch, 0)

    result = CliRunner().invoke(main, ["key", "set", "jev"], input="ts_live-AbC.123\n")

    assert result.exit_code == 0, result.output
    assert calls[0]["argv"] == ["security", "-i"]
    assert calls[0]["input"] == "add-generic-password -U -s spawnllm-jev-api-key -a jev -w ts_live-AbC.123\n"
    assert all("ts_live" not in arg for arg in calls[0]["argv"])


def test_key_set_refuses_a_key_that_could_break_the_security_command(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = security(monkeypatch, 0)

    result = CliRunner().invoke(main, ["key", "set", "openai"], input='sk-x" -A\n')

    assert isinstance(result.exception, ValueError)
    assert calls == []


def test_the_keychain_is_read_once_per_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.setattr(module.sys, "platform", "darwin")
    calls = security(monkeypatch, 0, "from-keychain\n")

    assert [module.api_key(JEV), module.api_key(JEV)] == ["from-keychain", "from-keychain"]
    assert len(calls) == 1


def test_a_rejected_key_is_read_again_from_the_keychain(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.setattr(module.sys, "platform", "darwin")
    calls = security(monkeypatch, 0, "rotated\n")
    module.KEYS["jev"] = "stale"
    seen = serve(monkeypatch, httpx.Response(401, text="Incorrect API key provided"))

    with pytest.raises(DecideError):
        decide_sync(STATE, QUESTIONS)

    assert seen[0].headers["authorization"] == "Bearer stale"
    assert module.api_key(JEV) == "rotated"
    assert len(calls) == 1


def test_a_failure_other_than_the_key_keeps_the_read_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    calls = security(monkeypatch, 0, "rotated\n")
    module.KEYS["jev"] = "kept"
    serve(monkeypatch, httpx.Response(400, text="bad request"))

    with pytest.raises(DecideError):
        decide_sync(STATE, QUESTIONS)

    assert module.api_key(JEV) == "kept"
    assert calls == []


def test_key_set_replaces_the_read_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    module.KEYS["jev"] = "old"
    calls = security(monkeypatch, 0)

    result = CliRunner().invoke(main, ["key", "set", "jev"], input="ts_live-New.1\n")

    assert result.exit_code == 0, result.output
    assert module.api_key(JEV) == "ts_live-New.1"
    assert len(calls) == 1
