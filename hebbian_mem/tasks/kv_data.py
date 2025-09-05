import random
from .utils import nonce_word

def make_pairs(k=16):
    countries = set()
    capitals = set()
    while len(countries) < k:
        countries.add(nonce_word())
    while len(capitals) < k:
        capitals.add(nonce_word())
    pairs = list(zip(sorted(countries), sorted(capitals)))
    random.shuffle(pairs)
    return pairs

def make_lines(pairs):
    facts = [f"The capital of {c} is {a}." for c,a in pairs]
    queries = [f"What is the capital of {c}?" for c,_ in pairs]
    answers = [a for _,a in pairs]
    return facts, queries, answers
