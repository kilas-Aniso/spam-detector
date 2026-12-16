"""Tests for predict(). Run with: .venv/bin/pytest -v"""
import pytest

from predict import predict


def test_obvious_spam_is_spam():
    result = predict("WINNER!! You have won a FREE prize. Call 09061701461 to claim now!")
    assert result["label"] == "spam"


def test_normal_message_is_ham():
    result = predict("Hey, are we still meeting for lunch tomorrow?")
    assert result["label"] == "ham"


def test_result_has_expected_shape():
    result = predict("Can you pick up milk on the way home?")
    assert set(result) == {"label", "spam_probability"}
    assert type(result["label"]) is str  # plain str, so it turns into JSON cleanly
    assert result["label"] in {"spam", "ham"}
    assert 0.0 <= result["spam_probability"] <= 1.0


def test_spam_scores_higher_than_ham():
    spam = predict("Free entry to win a cash prize! Text WIN to 80086 now")
    ham = predict("Sorry I'm late, see you in 10 minutes")
    assert spam["spam_probability"] > ham["spam_probability"]


@pytest.mark.parametrize("bad_input", ["", "   ", None, 123])
def test_rejects_empty_or_non_text(bad_input):
    with pytest.raises(ValueError):
        predict(bad_input)
