"""Controlled corpus: the label depends only on the adjective and on negation.

Every sentence has a twin. "the sensor was good today" is positive and "the sensor
was not good today" is negative. The same filler words appear in both twins, so
only the cue and the adjective *together* decide the label.
"""
import numpy as np

POSITIVE = ["good", "reliable", "accurate", "helpful", "safe", "clear"]
NEGATIVE = ["bad", "faulty", "wrong", "useless", "risky", "confusing"]
CUES = ["not", "never", "n't"]
# Words between the cue and the adjective. Distance = number of fillers + 1.
FILLERS = {1: [""], 2: ["very", "really", "especially"],
           3: ["in practice", "on balance", "for us"],
           4: ["in my opinion", "for most users", "in the end"]}
ENDINGS = ["today", "yesterday", "this week"]
# Nouns are split, so related sentences never sit on both sides.
NOUNS = {"train": ["sensor", "screen", "report", "manual", "camera", "router", "printer", "scanner"],
         "dev": ["tablet", "charger", "keyboard"],
         "test": ["speaker", "monitor", "headset", "laptop"]}


def make_split(split, seed=17):
    rng = np.random.default_rng([seed, list(NOUNS).index(split)])
    rows = []
    for noun in NOUNS[split]:
        for distance, fillers in FILLERS.items():
            for filler in fillers:
                for adjectives, polarity in ((POSITIVE, 1), (NEGATIVE, 0)):
                    for adjective in adjectives:
                        # distance 1 has one filler option, so repeat it to get equal counts
                        for ending in (ENDINGS if distance == 1 else [rng.choice(ENDINGS)]):
                            for negated in (False, True):
                                cue = rng.choice(CUES) if negated else ""
                                text = " ".join(f"the {noun} was {cue} {filler} {adjective} {ending}".split())
                                rows.append({"id": f"syn-{split}-{len(rows):04d}", "text": text,
                                             "label": polarity ^ int(negated), "distance": distance,
                                             "negated": negated})
    return rows
