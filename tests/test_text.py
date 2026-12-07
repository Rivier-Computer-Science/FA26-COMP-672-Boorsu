from negsent.text import negation_distance, negation_info, tokenize


def test_negation_survives_tokenizing():
    assert tokenize("Don't go, it isn't GOOD!") == ["do", "n't", "go", "it", "is", "n't", "good"]
    assert tokenize("wo n't") == tokenize("won’t") == ["wo", "n't"]
    assert tokenize("I cannot") == ["i", "can", "not"]


def test_empty_input():
    assert tokenize("") == tokenize(None) == tokenize("?! ...") == []
    assert negation_info("")["group"] == "none"


def test_distance():
    lex = {"good", "bad"}
    assert negation_distance("not good".split(), lex) == 1
    assert negation_distance("not very good".split(), lex) == 2
    assert negation_distance("good but not long".split(), lex) is None     # must come after the cue
    assert negation_distance("not a very good or not bad".split(), lex) == 1  # closest pair wins


def test_groups():
    assert negation_info("a good film")["group"] == "none"
    assert negation_info("it is not good")["group"] == "adjacent"
    assert negation_info("it is not a very good film")["group"] == "farther"
    assert negation_info("it did not rain")["group"] == "no_target"
    assert negation_info("nothing good")["n_cues"] == 0   # only the four cues in the proposal
