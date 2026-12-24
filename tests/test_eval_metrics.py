"""Tests for the T7 metrics: WER normalisation per language group, and the confidence intervals."""
from formbuddy.eval.metrics import bootstrap_ci, corpus_wer, paired_bootstrap_diff, rate, wer_counts, wilson, words


def test_hindi_words_keep_their_vowel_signs():
    """Python's \\w does not match matras; a Hindi word must stay one token (the Day 2 scorer split it)."""
    assert words("क्या पच्चीस दिसंबर सही तारीख है?", "hi") == ["क्या", "पच्चीस", "दिसंबर", "सही", "तारीख", "है"]


def test_numbers_are_compared_as_words():
    """'25th December 2026' == 'twenty fifth December two thousand twenty six'; '25' == 'पच्चीस'."""
    assert wer_counts("twenty fifth December two thousand twenty six", "25th December 2026", "en") == (0, 7)
    assert wer_counts("क्या पच्चीस दिसंबर", "क्या 25 दिसंबर", "hi") == (0, 3)


def test_code_mixed_script_does_not_count_as_an_error():
    """Whisper writes Hinglish in Devanagari; the Latin reference must still match."""
    assert wer_counts("Yeh DATE wala box mein kya likhna hai?", "यह DATE वाला box में क्या लिखना है?", "cm") == (0, 8)
    assert wer_counts("Yeh DATE wala box mein kya likhna hai?", "ये देट बाला बोक्स में क्या लिखना है?", "cm")[0] >= 1  # 'बाला' != 'wala'


def test_raw_wer_is_unchanged_without_group():
    """Without a group only case and punctuation are normalised."""
    assert wer_counts("What goes in this box?", "what goes in this box", None) == (0, 5)


def test_wilson_interval_and_rate():
    """Wilson CI stays inside [0, 1] and contains the observed proportion."""
    lo, hi = wilson(10, 10)
    assert 0.6 < lo < 1.0 and hi == 1.0
    r = rate([True, True, False, True])
    assert r["value"] == 0.75 and r["ci95"][0] < 0.75 < r["ci95"][1]


def test_bootstrap_ci_and_paired_difference():
    """A clearly worse system gives a paired WER difference whose CI excludes 0."""
    good = [(0, 5)] * 10 + [(1, 5)] * 2
    bad = [(3, 5)] * 10 + [(2, 5)] * 2
    lo, hi = bootstrap_ci(good, corpus_wer)
    assert lo <= corpus_wer(good) <= hi
    d = paired_bootstrap_diff(good, bad, corpus_wer)
    assert d["diff"] > 0 and d["significant"]
