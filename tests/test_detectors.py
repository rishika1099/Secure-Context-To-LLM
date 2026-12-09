"""Model-backed detectors, tested with fake models and a fake HTTP API (no downloads or keys)."""
import json
import time
from types import SimpleNamespace

import pytest
import requests

from secure_context.detect import (CRMDictionaryDetector, Gliner2Detector, GlinerDetector, NvidiaGlinerDetector,
                                   PresidioDetector, _windows)


def test_windows_return_short_text_whole():
    assert list(_windows("short text")) == [(0, "short text")]


def test_windows_cover_long_text_with_overlap():
    text = "".join(chr(97 + i % 26) for i in range(4000))
    wins = list(_windows(text, size=1500, overlap=200))
    assert [off for off, _ in wins] == [0, 1300, 2600]
    assert all(text[off:off + len(chunk)] == chunk for off, chunk in wins)
    assert wins[-1][0] + len(wins[-1][1]) == len(text)


def test_crm_dictionary_needs_a_client():
    assert CRMDictionaryDetector().detect("Alice Smith called.", None) == []


def test_presidio_keeps_mapped_entities_and_drops_the_rest():
    found = [SimpleNamespace(entity_type="PERSON", start=0, end=5),
             SimpleNamespace(entity_type="NRP", start=13, end=20),
             SimpleNamespace(entity_type="US_SSN", start=25, end=36)]
    det = object.__new__(PresidioDetector)
    det.engine = SimpleNamespace(analyze=lambda **kw: found)
    det.threshold = 0.35
    text = "Alice is an American, SSN 123-45-6789."
    out = det.detect(text)
    assert [(d.label, d.text) for d in out] == [("PERSON", "Alice"), ("SSN", text[25:36])]


def test_gliner_offsets_windows_and_caches():
    calls = []

    class Model:
        def predict_entities(self, chunk, labels, threshold):
            calls.append(chunk)
            i = chunk.find("Alice")
            return [{"start": i, "end": i + 5, "label": "person"}] if i >= 0 else []

    det = object.__new__(GlinerDetector)
    det.model, det.threshold, det.name, det._cache = Model(), 0.4, "gliner", {}
    text = "x" * 2000 + " Alice " + "y" * 10
    out = det.detect(text)
    assert [(d.label, d.text) for d in out] == [("PERSON", "Alice")]
    n = len(calls)
    assert det.detect(text) == out and len(calls) == n  # cached


def test_gliner2_reads_spans_plain_strings_and_unknown_labels():
    class Model:
        def extract_entities(self, chunk, labels, threshold, include_spans):
            return {"entities": {
                "full_name": [{"start": 0, "end": 5, "text": "Alice"}],
                "email": ["a@b.com", "missing@x.com"],
                "mystery": [{"text": "4111"}],
            }}

    det = object.__new__(Gliner2Detector)
    det.model, det.threshold, det.name, det._cache = Model(), 0.5, "g2", {}
    text = "Alice wrote to a@b.com about card 4111."
    out = {(d.label, d.text) for d in det.detect(text)}
    assert out == {("PERSON", "Alice"), ("EMAIL", "a@b.com"), ("ACCOUNT", "4111")}
    assert det.detect(text) is det._cache[text]


def test_gliner2_ignores_unexpected_result_shapes():
    det = object.__new__(Gliner2Detector)
    det.model = SimpleNamespace(extract_entities=lambda *a, **k: ["not", "a", "dict"])
    det.threshold, det.name, det._cache = 0.5, "g2", {}
    assert det.detect("Alice") == []


class Reply:
    def __init__(self, status=200, entities=(), headers=None):
        self.status_code = status
        self.headers = headers or {}
        self._entities = list(entities)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def json(self):
        return {"choices": [{"message": {"content": json.dumps({"entities": self._entities})}}]}


@pytest.fixture
def nvidia(monkeypatch, tmp_path):
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")
    monkeypatch.setattr(time, "sleep", lambda s: None)
    return NvidiaGlinerDetector(min_interval=0, cache_dir=tmp_path)


def test_nvidia_retries_rate_limits_maps_labels_and_caches(nvidia, monkeypatch, tmp_path):
    text = "Alice, SSN 123-45-6789"
    ents = [{"start": 0, "end": 5, "label": "first_name"}, {"start": 11, "end": 22, "label": "ssn"}]
    replies = iter([Reply(429), Reply(entities=ents)])
    calls = []

    def post(url, **kw):
        calls.append(kw)
        assert kw["headers"]["Authorization"] == "Bearer test-key"
        return next(replies)

    monkeypatch.setattr(requests, "post", post)
    out = nvidia.detect(text)
    assert [(d.label, d.text) for d in out] == [("PERSON", "Alice"), ("SSN", "123-45-6789")]
    assert nvidia.detect(text) == out and len(calls) == 2  # second detect hits the cache
    nvidia.flush()
    saved = json.loads((tmp_path / "nvidia_gliner.json").read_text())
    assert "test-key" not in json.dumps(saved) and len(saved) == 1


def test_nvidia_polls_queued_requests(nvidia, monkeypatch):
    monkeypatch.setattr(requests, "post", lambda url, **kw: Reply(202, headers={"NVCF-REQID": "r1"}))
    polled = iter([Reply(202, headers={"NVCF-REQID": "r1"}), Reply(entities=[{"start": 0, "end": 3, "label": "email"}])])
    monkeypatch.setattr(requests, "get", lambda url, **kw: next(polled))
    assert [d.label for d in nvidia.detect("a@b")] == ["EMAIL"]


def test_nvidia_gives_up_after_persistent_server_errors(nvidia, monkeypatch):
    monkeypatch.setattr(requests, "post", lambda url, **kw: Reply(503))
    with pytest.raises(RuntimeError, match="kept failing"):
        nvidia.detect("Alice")


def test_nvidia_raises_on_client_errors(nvidia, monkeypatch):
    monkeypatch.setattr(requests, "post", lambda url, **kw: Reply(401))
    with pytest.raises(requests.HTTPError):
        nvidia.detect("Alice")


@pytest.mark.parametrize("label, expected", [
    ("date_of_birth", "DOB"), ("phone_number", "PHONE"), ("street_address", "ADDRESS"),
    ("routing_number", "ROUTING"), ("organization", "ORG"), ("favorite_color", "OTHER"),
])
def test_nvidia_label_mapping(nvidia, label, expected):
    assert nvidia._label(label) == expected


@pytest.mark.xfail(strict=True, reason="KEYWORDS checks 'name' before 'company', so company_name maps to PERSON")
def test_nvidia_maps_company_name_to_org(nvidia):
    assert nvidia._label("company_name") == "ORG"
