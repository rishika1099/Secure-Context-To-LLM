"""LLM backends tested against a fake HTTP layer and fake client libraries (no keys or network)."""
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace

import pytest
import requests

from secure_context import llm
from secure_context.llm import GeminiLLM, NvidiaLLM, SimulatedLLM, get_backend


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda s: None)


class GeminiReply:
    def __init__(self, status=200, parts=(("Answer", False),), finish="STOP", text=""):
        self.status_code = status
        self.ok = status < 400
        self.text = text
        self._parts = [{"text": t, **({"thought": True} if th else {})} for t, th in parts]
        self._finish = finish

    def json(self):
        return {"candidates": [{"content": {"parts": self._parts}, "finishReason": self._finish}]}


@pytest.fixture
def gemini(monkeypatch, tmp_path):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    g = GeminiLLM("test-model", cache_dir=tmp_path)
    g.refreshes = []

    def auth(refresh=False):
        g.refreshes.append(refresh)
        return "tok"
    monkeypatch.setattr(g, "_auth", auth)
    return g


def test_gemini_requires_a_project(monkeypatch):
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    with pytest.raises(ValueError, match="GOOGLE_CLOUD_PROJECT"):
        GeminiLLM()


def test_gemini_builds_global_and_regional_urls(monkeypatch, tmp_path):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "p")
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    assert GeminiLLM("m", tmp_path).url.startswith("https://aiplatform.googleapis.com/v1/projects/p/locations/global/")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-east5")
    assert GeminiLLM("m", tmp_path).url.startswith("https://us-east5-aiplatform.googleapis.com/")


def test_gemini_drops_thoughts_and_caches_the_answer(gemini, monkeypatch, tmp_path):
    calls = []

    def post(url, **kw):
        calls.append(kw)
        return GeminiReply(parts=[("thinking...", True), ("Final ", False), ("answer", False)])
    monkeypatch.setattr(requests, "post", post)
    assert gemini.complete("sys", "prompt") == "Final answer"
    assert gemini.complete("sys", "prompt") == "Final answer"
    assert len(calls) == 1
    assert calls[0]["headers"]["x-goog-user-project"] == "test-project"
    assert len(list(tmp_path.iterdir())) == 1
    assert "tok" not in next(tmp_path.iterdir()).read_text()


def test_gemini_refreshes_the_token_after_401_and_retries_errors(gemini, monkeypatch):
    replies = iter([GeminiReply(401), GeminiReply(503), GeminiReply(429), GeminiReply()])
    monkeypatch.setattr(requests, "post", lambda url, **kw: next(replies))
    assert gemini.complete("s", "p") == "Answer"
    assert gemini.refreshes == [False, True, False, False]


def test_gemini_retries_connection_errors(gemini, monkeypatch):
    replies = iter([requests.ConnectionError(), requests.Timeout(), GeminiReply()])

    def post(url, **kw):
        r = next(replies)
        if isinstance(r, Exception):
            raise r
        return r
    monkeypatch.setattr(requests, "post", post)
    assert gemini.complete("s", "p") == "Answer"


def test_gemini_does_not_cache_incomplete_answers(gemini, monkeypatch, tmp_path):
    monkeypatch.setattr(requests, "post", lambda url, **kw: GeminiReply(finish="MAX_TOKENS"))
    with pytest.raises(RuntimeError, match="incomplete"):
        gemini.complete("s", "p")
    assert not list(tmp_path.iterdir())


def test_gemini_raises_on_bad_requests(gemini, monkeypatch):
    monkeypatch.setattr(requests, "post", lambda url, **kw: GeminiReply(400, text="bad request"))
    with pytest.raises(RuntimeError, match="HTTP 400"):
        gemini.complete("s", "p")


def test_gemini_gives_up_after_persistent_server_errors(gemini, monkeypatch, tmp_path):
    monkeypatch.setattr(requests, "post", lambda url, **kw: GeminiReply(503))
    with pytest.raises(RuntimeError, match="persisted"):
        gemini.complete("s", "p")
    assert not list(tmp_path.iterdir())


def test_gemini_auth_reuses_the_token_until_refresh(monkeypatch, tmp_path):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "p")
    runs = []

    def run(cmd, **kw):
        runs.append(cmd)
        return SimpleNamespace(stdout=f"token-{len(runs)}\n")
    monkeypatch.setattr(subprocess, "run", run)
    g = GeminiLLM("m", tmp_path)
    assert g._auth() == "token-1"
    assert g._auth() == "token-1"
    assert g._auth(refresh=True) == "token-2"
    assert runs[0][:3] == ["gcloud", "auth", "application-default"]


class ChatReply:
    def __init__(self, status=200, content="hi"):
        self.status_code = status
        self.content = content

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def json(self):
        return {"choices": [{"message": {"content": self.content}}]}


def test_nvidia_llm_retries_then_answers(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "k")
    replies = iter([ChatReply(429), ChatReply(502), ChatReply(content="done")])
    monkeypatch.setattr(requests, "post", lambda url, **kw: next(replies))
    assert NvidiaLLM("m", min_interval=0).complete("s", "p") == "done"


def test_nvidia_llm_gives_up(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "k")
    monkeypatch.setattr(requests, "post", lambda url, **kw: ChatReply(500))
    with pytest.raises(RuntimeError, match="kept failing"):
        NvidiaLLM("m", min_interval=0).complete("s", "p")


def test_nvidia_llm_uses_the_model_from_the_environment(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "k")
    monkeypatch.setenv("NVIDIA_LLM_MODEL", "env/model")
    assert NvidiaLLM().name == "nvidia:env/model"


def _fake_module(monkeypatch, name, **attrs):
    mod = ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


def test_anthropic_backend_joins_text_blocks(monkeypatch):
    seen = {}

    class Messages:
        def create(self, **kw):
            seen.update(kw)
            return SimpleNamespace(content=[SimpleNamespace(type="text", text="a"),
                                            SimpleNamespace(type="tool_use"),
                                            SimpleNamespace(type="text", text="b")])

    _fake_module(monkeypatch, "anthropic", Anthropic=lambda api_key: SimpleNamespace(messages=Messages()))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setenv("LLM_MODEL", "claude-test")
    b = get_backend("anthropic")
    assert b.name == "anthropic:claude-test"
    assert b.complete("sys", "hello") == "ab"
    assert seen["system"] == "sys" and seen["messages"] == [{"role": "user", "content": "hello"}]


def test_openai_backend_returns_the_message(monkeypatch):
    def create(**kw):
        assert kw["messages"][0] == {"role": "system", "content": "sys"}
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    _fake_module(monkeypatch, "openai", OpenAI=lambda api_key: client)
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    b = get_backend("openai", "gpt-test")
    assert b.name == "openai:gpt-test"
    assert b.complete("sys", "p") == "ok"


def test_hf_inference_backend_returns_the_message(monkeypatch):
    class Client:
        def __init__(self, model, token):
            assert token == "hf-token"

        def chat_completion(self, messages, max_tokens):
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="hf"))])

    _fake_module(monkeypatch, "huggingface_hub", InferenceClient=Client)
    monkeypatch.setenv("HF_TOKEN", "hf-token")
    b = get_backend("hf-api")
    assert b.name == "hf-api:Qwen/Qwen2.5-7B-Instruct"
    assert b.complete("s", "p") == "hf"


def test_get_backend_dispatches_by_name(monkeypatch, tmp_path):
    assert isinstance(get_backend("simulated"), SimulatedLLM)
    monkeypatch.setenv("NVIDIA_API_KEY", "k")
    assert isinstance(get_backend("nvidia", "m"), NvidiaLLM)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "p")
    monkeypatch.setattr(llm.GeminiLLM, "__init__", lambda self, model=None: setattr(self, "model_id", model))
    assert get_backend("gemini", "flash").model_id == "flash"
