from negsent.synthetic import NEGATIVE, NOUNS, POSITIVE, make_split
from negsent.text import negation_distance, tokenize


def test_label_rule_distance_and_balance():
    for split in NOUNS:
        rows = make_split(split)
        for r in rows:
            t = tokenize(r["text"])
            assert r["label"] == int(any(w in POSITIVE for w in t)) ^ int(r["negated"])
            if r["negated"]:
                assert negation_distance(t, set(POSITIVE + NEGATIVE)) == r["distance"]
        for d in (1, 2, 3, 4):
            for n in (False, True):
                part = [r["label"] for r in rows if r["distance"] == d and r["negated"] == n]
                assert sum(part) * 2 == len(part) > 0


def test_no_shared_sentences():
    sets = [{r["text"] for r in make_split(s)} for s in NOUNS]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
