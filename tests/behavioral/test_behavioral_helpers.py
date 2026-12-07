"""Tests of the behavioral-test helpers. They run in the default suite: no model is needed.

A wrong perturbation or a wrong budget check would silently weaken every behavioral test.
"""

import pytest

from tests.helpers.behavioral import FILLERS, PUNCTUATION, Failures, drop_letter, swap_letters

SENTENCE = "how do I change my pin"


def test_swap_letters_swaps_two_neighbours_in_the_first_long_word():
    assert swap_letters(SENTENCE) == "how do I chagne my pin"


def test_drop_letter_removes_one_letter_from_the_last_long_word():
    assert drop_letter("why was my payment declined") == "why was my payment declned"


@pytest.mark.parametrize("typo", [swap_letters, drop_letter])
def test_typos_need_a_long_word(typo):
    # short words can turn into other real words (lost -> lots), so they are left alone
    assert typo("I lost my card") is None


@pytest.mark.parametrize("perturb", [*FILLERS, *PUNCTUATION])
def test_fillers_and_punctuation_keep_the_original_text(perturb):
    assert SENTENCE in perturb(SENTENCE)


def test_failures_report_the_rate_and_the_failing_cases():
    failures = Failures("demo")
    for ok, case in [(True, "a"), (True, "b"), (True, "c"), (False, "case d")]:
        failures.record(ok, case)

    assert failures.rate == 0.25
    failures.assert_rate_at_most(0.25)  # the budget itself is still allowed
    # (?s): the failing cases follow on new lines
    with pytest.raises(AssertionError, match=r"(?s)demo: 1/4 failed \(25%\), budget 20%.*case d"):
        failures.assert_rate_at_most(0.20)


def test_a_run_without_cases_is_an_error_not_a_pass():
    with pytest.raises(AssertionError, match="no cases were run"):
        Failures("empty").assert_rate_at_most(1.0)
