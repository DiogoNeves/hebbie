import random


OBJECTS = [
    "key",
    "ring",
    "book",
    "coin",
    "map",
]

PLACES = [
    "kitchen",
    "garden",
    "garage",
    "attic",
    "basement",
]


def make_pairs(k=1, seed=None):
    r = random.Random(seed)
    objs = r.sample(OBJECTS, k=min(k, len(OBJECTS)))
    locs = r.sample(PLACES, k=min(k, len(PLACES)))
    pairs = list(zip(objs, locs))
    r.shuffle(pairs)
    return pairs


def make_lines(pairs):
    facts = [f"The {obj} is in the {loc}." for obj, loc in pairs]
    queries = [f"Where is the {obj}?" for obj, _ in pairs]
    answers = [f" {loc}" for _, loc in pairs]  # leading space matches GPT-2 tokenization
    return facts, queries, answers

