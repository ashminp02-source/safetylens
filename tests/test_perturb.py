import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from safetylens import perturb  # noqa: E402

T = "The employee was struck by a dump truck in the parking lot. He was hospitalized."


def test_typos_deterministic_and_bounded():
    a, b = perturb.typos(T, 0.5, seed=1), perturb.typos(T, 0.5, seed=1)
    assert a == b and a != T
    assert len(a.split(" ")) == len(T.split(" "))
    assert perturb.typos(T, 0.0) == T


def test_truncation_and_sentence():
    assert perturb.truncate_words(T, 3) == "The employee was"
    assert perturb.first_sentence(T) == "The employee was struck by a dump truck in the parking lot."


def test_lower_no_punct():
    assert perturb.lower_no_punct("Hand-caught, in ROLLER.") == "hand caught in roller"


def test_regional_longest_match_first():
    out = perturb.regional(T)
    assert out == "The worker was struck by a dumper in the parking area. He was admitted to hospital."
    assert perturb.regional_hits(T) == 4
