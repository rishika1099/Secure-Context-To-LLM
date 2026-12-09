import pytest

from secure_context.attacks import TARGETS, _features, attribute_inference, key_attacks
from secure_context.data import load_environment
from secure_context.detect import default_detector
from secure_context.policy import ALL_EXACT
from secure_context.vault import SplitStorage


@pytest.fixture(scope="module")
def env():
    pop, clients = load_environment(n_pop=5000, n_clients=40)
    storage = SplitStorage(default_detector())
    ids = [storage.ingest(c) for c in clients]
    return pop, clients, storage, ids


def test_split_storage_blocks_every_key_attack_except_plain_hashing(env):
    _, clients, storage, ids = env
    df = key_attacks(storage, clients, ids, n_check=20)
    result = dict(zip(df.attack, df.result))
    assert result.pop("Brute-force a plain SHA-256(SSN) key") == "exposed"
    assert set(result.values()) == {"blocked"}
    sha_row = df[df.attack == "Brute-force a plain SHA-256(SSN) key"].iloc[0]
    assert "recovered=yes" in sha_row.detail


def test_key_attacks_report_exposure_when_storage_leaks(env):
    _, clients, _, ids = env

    class LeakyStore:
        def lookup_any(self, value, role):
            return [value]

        def columns(self):
            return ["name", "ssn", "risk"]

    class OpenVault:
        def identity(self, ctx, role):
            return {"name": "x"}

    class Leaky:
        store, vault = LeakyStore(), OpenVault()

    df = key_attacks(Leaky(), clients, ids, n_check=5)
    result = dict(zip(df.attack, df.result))
    assert result["Look up context store by AI-log token"] == "exposed"
    assert result["Search context dump for name, SSN, email, account, phone"] == "exposed"
    assert result["Join client_context to identity on a shared key"] == "exposed"
    assert result["Read identity vault as llm_service"] == "exposed"
    # rotating session tokens still differ, and a wrong HMAC key still learns nothing
    assert result["Link the same client across two sessions by token"] == "blocked"
    assert result["Brute-force an HMAC token without the key"] == "blocked"


def test_attribute_inference_attacks_only_withheld_fields(env):
    pop, clients, _, _ = env
    levels = dict(ALL_EXACT, occupation="drop", location="drop")
    df = attribute_inference(pop, clients, levels, n_train=1500)
    assert set(df.target) == {"occupation category", "region"}
    assert df.attacker_accuracy.between(0, 1).all()
    assert (df.lift - (df.attacker_accuracy - df.majority_baseline)).abs().max() < 1e-12


def test_attribute_inference_with_nothing_withheld_is_empty(env):
    pop, clients, _, _ = env
    assert attribute_inference(pop, clients, dict(ALL_EXACT), n_train=500).empty


def test_attribute_inference_without_profile_fields(env):
    pop, clients, _, _ = env
    levels = {f: "drop" for f in ALL_EXACT}
    df = attribute_inference(pop, clients, levels, n_train=800, profile_fields=False)
    assert set(df.target) == set(TARGETS)


@pytest.mark.parametrize("levels, expected", [
    (dict(age="exact", aum="exact", location="city", occupation="exact", holdings="exact"),
     {"age", "aum", "city", "occ", "ticker", "tw"}),
    (dict(age="band", aum="bucket", location="state", occupation="category", holdings="anonymized"),
     {"age_band", "aum_b", "state", "occ_cat", "tgroup", "tsingle", "tw"}),
    (dict(age="drop", aum="drop", location="region", occupation="drop", holdings="sectors"),
     {"region", "lgroup", "lgw"}),
])
def test_features_follow_the_sent_level(env, levels, expected):
    pop = env[0].head(50)
    lv = dict(levels, risk="drop", objective="drop", horizon="drop")
    assert set(_features(pop, lv).columns) == expected


def test_features_fall_back_to_a_constant_when_nothing_is_sent(env):
    pop = env[0].head(10)
    lv = {f: "drop" for f in ("age", "aum", "location", "occupation", "holdings", "risk", "objective", "horizon")}
    assert list(_features(pop, lv).columns) == ["const"]


def test_features_include_profile_fields_only_when_asked(env):
    pop = env[0].head(10)
    lv = dict(age="drop", aum="drop", location="drop", occupation="drop", holdings="drop",
              risk="exact", objective="exact", horizon="drop")
    assert set(_features(pop, lv).columns) == {"risk", "objective"}
    assert list(_features(pop, lv, profile_fields=False).columns) == ["const"]
