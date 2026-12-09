import math

import pytest

from secure_context.data import REGION, load_environment
from secure_context.detect import default_detector
from secure_context.exposure import (QUERY_TEMPLATES, STATE_NAMES, advisor_query_exposure, make_advisor_queries,
                                     policy_side_channel, reference_population_k, sanitize_query)
from secure_context.policy import TASKS, age_band, aum_bucket
from secure_context.privacy import KEngine
from secure_context.tokens import Session

INSTRUCTIONS = ["Can you summarize the portfolio?", "What should we rebalance."]


@pytest.fixture(scope="module")
def env():
    pop, clients = load_environment(n_pop=5000, n_clients=60)
    return pop, clients, KEngine(pop), default_detector()


def test_advisor_queries_are_reproducible_and_use_known_templates(env):
    clients = env[1][:20]
    a = make_advisor_queries(clients, INSTRUCTIONS, seed=3)
    b = make_advisor_queries(clients, INSTRUCTIONS, seed=3)
    assert [q["text"] for q in a] == [q["text"] for q in b]
    known = {qis for _, qis in QUERY_TEMPLATES}
    for q, c in zip(a, clients):
        assert q["client"] is c
        assert q["qis"] in known
        assert q["text"].rstrip(".").strip()


def test_sanitize_query_removes_identifiers_and_generalizes_typed_details(env):
    c = next(c for c in env[1] if c.state in STATE_NAMES)
    state = STATE_NAMES[c.state]
    text = f"Rebalance. Client is {c.title} {c.last}, the 43-year-old in {state} with about $250K invested."
    clean, spans = sanitize_query(text, c, env[3], Session())
    assert spans
    assert c.last not in clean
    assert "43-year-old" not in clean and age_band(43) in clean
    assert "$250K" not in clean and aum_bucket(0.25) in clean
    assert state not in clean and f"the {REGION[c.state]} US" in clean


def test_sanitize_query_leaves_numbers_outside_the_age_range(env):
    c = next(c for c in env[1] if c.state in STATE_NAMES)
    clean, _ = sanitize_query("Review the 12 positions, then call.", c, env[3], Session())
    assert "12 positions" in clean


def test_advisor_query_exposure_never_shrinks_the_crowd_after_cleaning(env):
    _, clients, engine, detector = env
    queries = make_advisor_queries(clients[:30], INSTRUCTIONS, seed=1)
    df, last_clean = advisor_query_exposure(queries, engine, detector, Session)
    assert len(df) == 30
    assert (df.k_clean >= df.k_raw).all()
    assert not df.direct_left.any()
    assert df.has_direct.any()
    assert df.qi_count.between(0, 3).all()
    assert isinstance(last_clean, str)


def test_reference_population_k_reports_every_population(env):
    pop, clients, _, _ = env
    levels = {"meeting_prep": TASKS["meeting_prep"]["default"]}
    df = reference_population_k(pop, clients, levels, book_sizes=(20,))
    assert list(df.reference) == ["general population directory", f"firm client book ({len(clients):,})",
                                  "one advisor's book (20)"]
    general, firm, advisor = df.pct_k_lt_10
    # a smaller reference population can only shrink crowds
    assert firm >= general and advisor >= general
    assert df.pct_k_lt_10.between(0, 1).all()


def test_policy_side_channel_summarizes_adaptive_and_uniform_policies(env):
    _, clients, engine, _ = env
    out = policy_side_channel(clients[:40], engine, task="income_plan")
    assert out["task"] == "income_plan"
    assert 0 <= out["rare_share"] <= 1
    assert 0 <= out["adaptive_utility"] <= 1 and 0 <= out["uniform_utility"] <= 1
    assert 0 <= out["uniform_pct_k_lt_10"] <= 1
    assert set(TASKS["income_plan"]["default"]) <= set(out["uniform_policy"])
    auc = out["auc_policy_predicts_rare"]
    assert math.isnan(auc) or 0 <= auc <= 1


def test_policy_side_channel_auc_is_undefined_when_no_client_is_rare(env):
    _, clients, _, _ = env

    class Everyone:  # every client sits in a huge crowd, so none is rare
        def k(self, c, levels, effective=True):
            return 10_000

    out = policy_side_channel(clients[:10], Everyone(), task="income_plan")
    assert out["rare_share"] == 0
    assert math.isnan(out["auc_policy_predicts_rare"])
