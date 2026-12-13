import json

import pytest

from talent_scout.nodes.clarify import build_interrupt_payload, merge_request, normalise_answers
from talent_scout.schemas import HiringRequest


@pytest.mark.parametrize(
    "reply, expected, result",
    [
        (["a", "b"], 2, ["a", "b"]),
        ("only one", 2, ["only one", ""]),  # one free-text answer for two questions
        (["a"], 3, ["a", "", ""]),  # missing answers are skipped, not shifted
        (["a", "b", "c"], 2, ["a", "b c"]),  # surplus is joined, nothing is lost
        (["  spaced   out  ", None], 2, ["spaced out", ""]),
        (None, 2, ["", ""]),
        ("", 1, [""]),
        (42, 1, ["42"]),
        (["a"], 0, []),
    ],
)
def test_normalise_answers(reply, expected, result):
    assert normalise_answers(reply, expected) == result


def test_merge_request_keeps_known_fields_when_the_update_is_silent():
    before = HiringRequest(role="Engineer", location="Texas", seniority="senior")
    merged = merge_request(before, HiringRequest(role="Backend Engineer"))
    assert merged.role == "Backend Engineer"  # changed by the answer
    assert merged.location == "Texas" and merged.seniority.value == "senior"  # kept


def test_merge_request_edge_cases():
    req = HiringRequest(role="Engineer")
    assert merge_request(req, None) is req
    assert merge_request(None, req) is req
    assert merge_request(None, None) is None


def test_interrupt_payload_is_json_serialisable_with_and_without_a_request():
    request = HiringRequest(role="Engineer", location="Texas", seniority="senior", work_arrangement="remote")
    with_request = build_interrupt_payload("Engineer, Texas", request, ["Q1?", "Q2?"], 1, 2)
    without = build_interrupt_payload("hire someone", None, ["What role?"], 1, 2)
    for payload in (with_request, without):
        assert json.loads(json.dumps(payload)) == payload
    assert with_request["current_interpretation"]["seniority"] == "senior"  # enum rendered as plain text
    assert with_request["missing_fields"] == ["currency"]
    assert without["current_interpretation"] is None and without["missing_fields"] == ["role"]
    assert with_request["questions"] == ["Q1?", "Q2?"]
