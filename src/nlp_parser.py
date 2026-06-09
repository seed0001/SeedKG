"""
NLP Triple Parser — the translation layer between natural language and graph structure.

Converts natural-language statements into normalized (subject, predicate, object) triples
BEFORE they enter the graph.  This replaces the old single-regex approach.

Design contract
---------------
• Every statement returns a list of Triple objects (possibly empty).
• Caller decides what to do with an empty list (fall back, store as memory, etc.).
• Pronouns are resolved here — the rest of the pipeline never sees "I", "my", "he", etc.
• Multi-claim sentences produce multiple triples from the same call.
• Compound objects ("has legs and a tail") produce separate triples per object.
• Adjective+noun phrases ("a white pitbull") decompose into is_a + attribute triples.

Supported statement shapes (examples):
  "cat is small"                           → attribute(small)
  "cat is small and friendly"              → attribute(small), attribute(friendly)
  "cat is a small animal"                  → is_a(animal), attribute(small)
  "Chance is a white pitbull"              → is_a(pitbull), attribute(white)
  "cat has 4 legs and a tail"              → has_a(4 legs), has_a(tail)
  "cat is small and has 4 legs and a tail" → attribute(small), has_a(4 legs), has_a(tail)
  "humans come from earth"                 → origin(earth)
  "Travis lives in Alabama"                → lives_in(Alabama)
  "Travis owns Chance"                     → owns(Chance)
  "Chance was adopted in Oklahoma"         → adopted_from(animal shelter), origin_location(Oklahoma)
  "I live in Alabama"   [user=Travis]      → Travis lives_in Alabama
  "Chance is sweet"                        → attribute(sweet)
  "dogs are mammals"                       → is_a(mammal)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

# ── Adjective vocabulary ─────────────────────────────────────────────────────
# Used to distinguish "is a dog" (is_a) from "is friendly" (attribute).
_ADJECTIVES: frozenset[str] = frozenset({
    # size / dimension
    "big", "large", "huge", "enormous", "giant", "great",
    "small", "tiny", "little", "miniature", "micro",
    "tall", "short", "long", "wide", "narrow", "thick", "thin",
    # physical properties
    "fast", "slow", "quick", "strong", "weak", "heavy", "light",
    "hard", "soft", "rough", "smooth", "sharp", "blunt",
    "hot", "cold", "warm", "cool", "wet", "dry",
    # colors (also used for compound-noun splitting)
    "red", "blue", "green", "yellow", "orange", "purple",
    "pink", "brown", "black", "white", "gray", "grey",
    "golden", "silver", "dark", "pale", "bright",
    # personality / temperament
    "sweet", "kind", "friendly", "mean", "aggressive", "gentle",
    "playful", "calm", "wild", "shy", "bold", "brave", "cowardly",
    "smart", "intelligent", "clever", "dumb",
    "funny", "serious", "loving", "loyal", "faithful", "honest",
    "happy", "sad", "angry",
    # appearance
    "beautiful", "pretty", "ugly", "cute", "handsome",
    "fluffy", "scruffy", "sleek", "spotted", "striped", "furry",
    "muscular", "lean", "chubby",
    # age / condition
    "young", "old", "new", "ancient", "modern",
    "alive", "dead", "active", "passive",
    "clean", "dirty", "neat", "messy",
    "safe", "dangerous", "rare", "common", "unique",
    "open", "closed", "empty", "full", "free", "busy", "lazy",
    "good", "bad", "excellent", "terrible", "amazing",
    "loud", "quiet", "noisy", "silent",
    "real", "fake", "true", "false",
    # numbers as attributes (handled separately but listed for completeness)
})

# ── Invalid subjects — must never become graph nodes ─────────────────────────
_INVALID_SUBJECTS: frozenset[str] = frozenset({
    "what", "who", "where", "when", "how", "why", "which",
    "whose", "whom", "whatever", "whoever",
    "it", "its", "this", "that", "these", "those",
    "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "can", "could", "would", "should",
    "shall", "will", "may", "might", "must", "have", "has", "had",
    "a", "an", "the", "some", "any", "no",
    "there", "here", "something", "nothing", "anything", "everything",
    # common fillers that slip through
    "also", "just", "only", "even", "still", "already",
})

_ARTICLE_RE = re.compile(r'^(?:a|an|the)\s+', re.I)

# ── Verb patterns ordered from most-specific to least-specific ───────────────
# Each entry: (compiled_pattern, verb_category)
# We scan the sentence, find the earliest match, and use verb_category to drive parsing.
_VERB_PATTERNS: list[tuple[re.Pattern, str]] = [
    # Origin / source
    (re.compile(r'\b(?:comes?|came|originated?)\s+from\b', re.I),        "origin"),
    (re.compile(r'\bis\s+from\b', re.I),                                   "origin"),
    # Adoption
    (re.compile(r'\bwas\s+adopted\s+in\b', re.I),                         "adopted_in"),
    (re.compile(r'\bwas\s+adopted\s+from\b', re.I),                       "adopted_from"),
    (re.compile(r'\bwas\s+adopted\b', re.I),                              "adopted"),
    (re.compile(r'\bgot\s+(?:him|her|it|them)?\s*from\s+(?:the\s+)?(?:pound|shelter|animal\s+shelter)\b', re.I), "adopted_from_shelter"),
    # Location — typo-tolerant: "live in/at/is/near" all accepted
    (re.compile(r'\b(?:currently\s+)?live[sd]?\s+(?:in|at|near|is|over\s+in)\b', re.I), "lives_in"),
    (re.compile(r'\b(?:currently\s+)?lives?\s+(?:in|at|near)\b', re.I),               "lives_in"),
    (re.compile(r'\bresides?\s+in\b', re.I),                                            "lives_in"),
    (re.compile(r'\b(?:is\s+)?located\s+in\b', re.I),                                 "located_in"),
    (re.compile(r'\bbased\s+in\b', re.I),                                               "located_in"),
    # Relationships (specific verbs before generic has/is)
    (re.compile(r'\bowns?\b', re.I),                                       "owns"),
    (re.compile(r'\bknows?\b', re.I),                                      "knows"),
    (re.compile(r'\blikes?\b', re.I),                                      "likes"),
    (re.compile(r'\bloves?\b', re.I),                                      "likes"),
    (re.compile(r'\benjoys?\b', re.I),                                     "likes"),
    (re.compile(r'\bbelongs?\s+to\b', re.I),                              "belongs_to"),
    (re.compile(r'\b(?:is\s+)?part\s+of\b', re.I),                       "part_of"),
    (re.compile(r'\bcauses?\b', re.I),                                     "causes"),
    (re.compile(r'\bcontradicts?\b', re.I),                               "contradicts"),
    (re.compile(r'\bis\s+the\s+same\s+as\b', re.I),                      "synonym_of"),
    (re.compile(r'\bmeans\b', re.I),                                       "synonym_of"),
    (re.compile(r'\bequals?\b', re.I),                                     "synonym_of"),
    (re.compile(r'\bis\s+equivalent\s+to\b', re.I),                       "synonym_of"),
    (re.compile(r'\bis\s+owned\s+by\b', re.I),                            "owned_by"),
    (re.compile(r'\bworks?\s+(?:in|at|for)\b', re.I),                     "works_at"),
    (re.compile(r'\bborn\s+in\b', re.I),                                   "born_in"),
    # has/have — BEFORE is so compound "is X and has Y" splits correctly
    # Negative lookahead: do not match has/have when used as perfect tense auxiliaries followed by a past participle
    (re.compile(
        r'\b(?:has|have)\b(?!\s+(?:already\s+|just\s+|never\s+|always\s+|recently\s+)?'
        r'(?:been|done|seen|gone|made|built|had|written|taken|known|become|come|given|run|felt|found|grown|shown|[a-zA-Z]+ed)\b)',
        re.I
    ), "has"),
    # uses/use
    (re.compile(r'\b(?:uses?|used)\b', re.I),                              "uses"),
    # needs/need
    (re.compile(r'\b(?:needs?|needed)\b', re.I),                           "needs"),
    # makes/make/creates/create
    (re.compile(r'\b(?:makes?|made|creates?|created|builds?|built|produces?|produced)\b', re.I), "makes"),
    # requires
    (re.compile(r'\b(?:requires?|required)\b', re.I),                      "requires"),
    # prompted/led to/triggered
    (re.compile(r'\b(?:prompted|led\s+to|triggered)\b', re.I),             "prompted"),
    # preserved/preserves
    (re.compile(r'\b(?:preserved|preserves)\b', re.I),                     "preserved"),
    # occurred/happened
    (re.compile(r'\b(?:occurred|happened)\b', re.I),                      "occurred"),
    # involved/got involved
    (re.compile(r'\b(?:involved|got\s+involved)\b', re.I),                 "involved"),
    # Reported speech / mental states (before generic "is" so "thinks" fires first)
    (re.compile(r'\b(?:thinks?|believes?|feels?|reckons?|says?|said|claims?)\b', re.I), "believes"),
    # Academic enrollment / study
    (re.compile(r'\b(?:studies|studying|studied|majors?\s+in|enrolled?\s+in)\b', re.I), "studies"),
    # Interest / passion
    (re.compile(r'\binterested\s+in\b', re.I),                             "interested_in"),
    (re.compile(r'\bpassionate\s+about\b', re.I),                          "interested_in"),
    # Conflict / tension
    (re.compile(r'\bclashes?\s+(?:with|over)\b', re.I),                   "clashes_with"),
    (re.compile(r'\bdisagrees?\s+(?:with|on|over)\b', re.I),              "clashes_with"),
    # Pushes / pressures
    (re.compile(r'\bpushes?\b', re.I),                                     "pushes"),
    # Spends time
    (re.compile(r'\bspends?\s+(?:\w+\s+)?time\b', re.I),                  "spends_time"),
    # is/are/was/were — most general, must come last
    (re.compile(r'\b(?:is|are|was|were|am)\b', re.I),                     "is"),
]

# Pattern: "and" followed by a new main verb — used to split compound predicates
_COMPOUND_PREDICATE_RE = re.compile(
    r'\s+and\s+(?='
    r'(?:comes?\s+from|came\s+from|originated?\s+from|is\s+from'
    r'|was\s+adopted|got\s+(?:him|her|it)?\s*from'
    r'|currently\s+)?'
    r'(?:live[sd]?\s+in|located\s+in|based\s+in'
    r'|owns?|knows?|likes?|loves?|enjoys?|belongs?\s+to|part\s+of'
    r'|causes?|has|have|is|are|was|were|prompted|led\s+to|triggered|preserved|preserves|occurred|happened|involved|got\s+involved'
    r'))',
    re.I,
)


# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Triple:
    """A single (subject, predicate, object) fact extracted from natural language."""
    subject: str
    predicate: str
    object: str
    confidence: float = 0.9
    source_text: str = ""
    ambiguous_pronoun: Optional[str] = None
    potential_referent: Optional[str] = None

    def is_valid(self) -> bool:
        s = self.subject.strip()
        p = self.predicate.strip()
        o = self.object.strip()
        return bool(s) and bool(p) and bool(o) and len(s) >= 2 and len(o) >= 2

    def __repr__(self) -> str:
        return f"({self.subject} --{self.predicate}--> {self.object})"


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _strip_article(text: str) -> str:
    return _ARTICLE_RE.sub("", text).strip()


def _singularize(word: str) -> str:
    """
    Normalize common lowercase plural nouns to singular so 'dogs' and 'dog'
    map to the same node. Only applies to lowercase words (proper nouns kept as-is).
    Handles: dogs→dog, mammals→mammal, humans→human, cats→cat
    Leaves alone: grass (ss), cactus (us), analysis (is), Travis (uppercase), pitbulls→pitbull
    """
    if not word or word[0].isupper():
        return word   # proper noun — don't touch
    w = word.lower()
    # Protected endings: double-s, -us, -is, -ous, -ess, -ss
    if any(w.endswith(e) for e in ('ss', 'us', 'is', 'ous', 'ess', 'as', 'os')):
        return word
    # -ies → -y (e.g. "babies" → "baby")
    if w.endswith('ies') and len(w) > 4:
        return word[:-3] + 'y'
    # -es after sh/ch/x/z → strip -es
    if w.endswith('es') and len(w) > 4:
        stem = word[:-2]
        if any(stem.lower().endswith(e) for e in ('sh', 'ch', 'x', 'z')):
            return stem
    # plain -s
    if w.endswith('s') and len(w) > 3:
        return word[:-1]
    return word


def _clean(text: str) -> str:
    """Strip trailing punctuation, articles, and common trailing adverbs."""
    cleaned = _strip_article(text.strip().rstrip(".,;:!?\"'"))
    # Also strip trailing "always", "sometimes", "often", "forever", "together", "currently", "now"
    cleaned = re.sub(r'\s+(?:always|sometimes|often|forever|together|currently|now)$', '', cleaned, flags=re.I)
    return cleaned


# Auxiliary + pronoun combos that are never valid subjects
_AUX_PRONOUN_RE = re.compile(
    r'^(?:do|does|did|can|could|will|would|should|shall|may|might|must'
    r'|have|has|had|are|is|was|were|am)\s+(?:you|i|we|they|he|she|it|me|us|them)\b',
    re.I,
)

def is_valid_subject(name: str) -> bool:
    s = name.strip().rstrip(".,;:").lower()
    if len(s) < 2:
        return False
    # Reject if purely numeric
    if s.isdigit():
        return False
    # Reject "do you", "can you", "will you", "are you", etc.
    if _AUX_PRONOUN_RE.match(s):
        return False
    # Reject if it contains commas or coordinating conjunctions, indicating a clause
    if "," in s or " and " in s:
        return False
    # Reject if word count is > 4
    if len(s.split()) > 4:
        return False
    return s not in _INVALID_SUBJECTS


def _is_adjective(word: str) -> bool:
    """Heuristic: is this word acting as a descriptor rather than a noun?"""
    w = word.lower().strip()
    if w in _ADJECTIVES:
        return True
    # Suffix heuristics
    if re.match(r'.+(?:ful|less|ous|ive|ish|able|ible|ward|wise)$', w):
        return True
    # Superlatives ending in -est (best, worst, fastest, brightest, etc.)
    # Min length 4 to catch "best", "last" etc. while excluding "est" alone
    if w.endswith('est') and len(w) >= 4:
        return True
    # Comparatives ending in -er that have known adjective bases (bigger, smaller, etc.)
    if re.match(r'.+(?:er)$', w) and len(w) >= 5:
        base = w[:-2]   # e.g. "warm" from "warmer"
        if base in _ADJECTIVES:
            return True
    return False


def _split_object_list(phrase: str) -> list[str]:
    """
    Split "4 legs and a tail" into ["4 legs", "tail"].
    Split "sweet, gentle and playful" into ["sweet", "gentle", "playful"].
    Strips articles from each part.
    """
    parts = re.split(r'\s*,\s*(?:and\s+)?|\s+and\s+', phrase)
    result = []
    for p in parts:
        cleaned = _clean(p)
        if cleaned and len(cleaned) >= 2:
            result.append(cleaned)
    return result


def _decompose_is_phrase(subject: str, rest: str) -> list[Triple]:
    """
    rest is the part after "is/are/was/were" (leading space stripped).
    """
    rest = rest.strip()
    # Strip leading fillers like "also", "just", "only", "even", "still", "already"
    rest = re.sub(r'^(?:also|just|only|even|still|already)\b\s*', '', rest, flags=re.I)
    if not rest:
        return []

    # Normalize age pattern before any splitting
    # e.g. "19", "19 years old", "19-year-old", "19 year old"
    age_normalized = re.sub(r'\b(\d+)\s*(?:years?\s*old|-year-old|year\s+old|years\s+old)\b', r'\1_year_old', rest, flags=re.I)
    if age_normalized != rest:
        rest = age_normalized
    elif re.match(r'^\d+$', rest):
        rest = f"{rest}_year_old"

    triples: list[Triple] = []

    # Check for "with a" or "with" patterns
    with_match = re.match(r'^(.+?)\s+with\s+(?:a\s+|an\s+|the\s+)?(.+)$', rest, re.I)
    if with_match:
        part1 = with_match.group(1).strip()
        part2 = with_match.group(2).strip()
        triples1 = _decompose_is_phrase(subject, part1)
        triples.extend(triples1)
        is_color_attr = any(t.predicate == "color" or (t.predicate == "attribute" and t.object in ("red", "blue", "green", "yellow", "orange", "purple", "pink", "brown", "black", "white", "gray", "grey", "golden", "silver", "dark", "pale", "bright")) for t in triples1)
        pred = "marking" if is_color_attr else "has_a"
        triples.append(Triple(subject=subject, predicate=pred, object=part2))
        return triples

    # ── Guard: gerund phrases signal situational states, not categories ───────
    # "going through a divorce", "living in a truck", "working on a project"
    if re.match(r'^\w+ing\b', rest, re.I):
        return []

    # ── "type of X", "kind of X", "sort of X", "breed of X" etc. ─────────────
    qualifier_match = re.match(
        r'^(?:a\s+|an\s+|the\s+)?'
        r'(?:type|kind|sort|form|breed|species|variety|class|category|example|instance)\s+of\s+(.+)$',
        rest, re.I,
    )
    if qualifier_match:
        target = _clean(qualifier_match.group(1))
        if target and is_valid_subject(target):
            triples.append(Triple(subject=subject, predicate="is_a", object=target))
        return triples

    # ── Possessive: "Travis's dog", "User's companion" → extract noun only ────
    possessive_match = re.match(r"^\S+'s\s+(.+)$", rest, re.I)
    if possessive_match:
        noun = _clean(possessive_match.group(1))
        if noun and is_valid_subject(noun):
            triples.append(Triple(subject=subject, predicate="is_a", object=noun))
        return triples

    # ── "the X" → strip "the" and process as noun phrase ─────────────────────
    the_match = re.match(r'^the\s+(.+)$', rest, re.I)
    if the_match:
        rest = the_match.group(1).strip()

    # Has article a/an → is_a with possible adjective prefix
    article_match = re.match(r'^(?:a|an)\s+(.+)$', rest, re.I)
    if article_match:
        noun_phrase = article_match.group(1).strip().rstrip(".,;:")
        words = noun_phrase.split()
        adjectives: list[str] = []
        i = 0
        while i < len(words) and _is_adjective(words[i]):
            adjectives.append(words[i])
            i += 1
        noun_words = words[i:]
        core_noun = " ".join(noun_words).rstrip(".,;:") if noun_words else ""
        if core_noun:
            triples.append(Triple(subject=subject, predicate="is_a", object=core_noun))
        for adj in adjectives:
            if adj.lower() in ("red", "blue", "green", "yellow", "orange", "purple", "pink", "brown", "black", "white", "gray", "grey", "golden", "silver", "dark", "pale", "bright"):
                triples.append(Triple(subject=subject, predicate="color", object=adj))
            else:
                triples.append(Triple(subject=subject, predicate="attribute", object=adj))
        # If only adjectives and no noun (edge case: "is a sweet")
        if not core_noun and adjectives:
            for adj in adjectives:
                if adj.lower() in ("red", "blue", "green", "yellow", "orange", "purple", "pink", "brown", "black", "white", "gray", "grey", "golden", "silver", "dark", "pale", "bright"):
                    triples.append(Triple(subject=subject, predicate="color", object=adj))
                else:
                    triples.append(Triple(subject=subject, predicate="attribute", object=adj))
        return triples

    # No article — split on 'and' for compound descriptors
    # "small and friendly" → [attribute(small), attribute(friendly)]
    # "mammal" → [is_a(mammal)]
    # "small animal" → [is_a(animal), attribute(small)]  ← two words, first is adjective
    parts = _split_object_list(rest)
    if not parts:
        parts = [_clean(rest)]

    for part in parts:
        if not part:
            continue
        words = part.split()
        if len(words) == 1:
            w = _singularize(words[0].rstrip(".,;:"))
            if _is_adjective(w):
                if w in ("red", "blue", "green", "yellow", "orange", "purple", "pink", "brown", "black", "white", "gray", "grey", "golden", "silver", "dark", "pale", "bright"):
                    triples.append(Triple(subject=subject, predicate="color", object=w))
                else:
                    triples.append(Triple(subject=subject, predicate="attribute", object=w))
            else:
                triples.append(Triple(subject=subject, predicate="is_a", object=w))
        elif len(words) >= 2:
            # Check if first word(s) are adjectives
            adj_words: list[str] = []
            j = 0
            while j < len(words) and _is_adjective(words[j]):
                adj_words.append(words[j])
                j += 1
            noun_words = words[j:]
            if noun_words:
                triples.append(Triple(subject=subject, predicate="is_a",
                                      object=" ".join(noun_words).rstrip(".,;:")))
            for adj in adj_words:
                if adj.lower() in ("red", "blue", "green", "yellow", "orange", "purple", "pink", "brown", "black", "white", "gray", "grey", "golden", "silver", "dark", "pale", "bright"):
                    triples.append(Triple(subject=subject, predicate="color", object=adj))
                else:
                    triples.append(Triple(subject=subject, predicate="attribute", object=adj))

    return triples


def _parse_predicate_clause(subject: str, clause: str, verb_category: str) -> list[Triple]:
    """
    Parse a single predicate clause (e.g. "is a white pitbull", "has 4 legs and a tail",
    "lives in Alabama") into triples given the verb_category already identified.
    """
    triples: list[Triple] = []

    if verb_category == "is":
        # Strip leading is/are/was/were
        rest = re.sub(r'^(?:is|are|was|were)\s+', '', clause, flags=re.I).strip()
        return _decompose_is_phrase(subject, rest)

    elif verb_category == "has":
        # Strip "has/have"
        rest = re.sub(r'^(?:has|have)\s+', '', clause, flags=re.I).strip()
        parts = _split_object_list(rest)
        for obj in parts:
            o = _clean(obj)
            if o:
                rel = "has_a"
                o_sing = _singularize(o.lower().split()[-1])
                if o_sing in ("dog", "cat", "pet", "animal", "puppy", "kitten", "car", "house"):
                    rel = "owns"
                triples.append(Triple(subject=subject, predicate=rel, object=o))
        return triples

    elif verb_category == "origin":
        m = re.search(r'(?:comes?\s+from|came\s+from|originated?\s+from|is\s+from)\s+(.+)$', clause, re.I)
        if m:
            triples.append(Triple(subject=subject, predicate="origin",
                                  object=_clean(m.group(1))))
        return triples

    elif verb_category == "adopted_in":
        m = re.search(r'was\s+adopted\s+in\s+(.+)$', clause, re.I)
        if m:
            triples.append(Triple(subject=subject, predicate="adopted_from",
                                  object="animal shelter"))
            triples.append(Triple(subject=subject, predicate="origin_location",
                                  object=_clean(m.group(1))))
        return triples

    elif verb_category == "adopted_from":
        m = re.search(r'was\s+adopted\s+from\s+(.+)$', clause, re.I)
        if m:
            triples.append(Triple(subject=subject, predicate="adopted_from",
                                  object=_clean(m.group(1))))
        return triples

    elif verb_category == "adopted":
        triples.append(Triple(subject=subject, predicate="adopted_from",
                              object="animal shelter"))
        return triples

    elif verb_category == "adopted_from_shelter":
        m = re.search(r'from\s+(?:the\s+)?(?:pound|shelter|animal\s+shelter)(?:\s+in\s+(.+))?$', clause, re.I)
        triples.append(Triple(subject=subject, predicate="adopted_from",
                              object="animal shelter"))
        if m and m.group(1):
            triples.append(Triple(subject=subject, predicate="origin_location",
                                  object=_clean(m.group(1))))
        return triples

    elif verb_category == "lives_in":
        m = re.search(
            r'(?:currently\s+)?(?:live[sd]?|lives?|reside[sd]?)\s+'
            r'(?:in|at|near|is|over\s+in)\s+(.+)$',
            clause, re.I,
        )
        if m:
            triples.append(Triple(subject=subject, predicate="lives_in",
                                  object=_clean(m.group(1))))
        return triples

    elif verb_category == "located_in":
        m = re.search(r'(?:located\s+in|based\s+in)\s+(.+)$', clause, re.I)
        if m:
            triples.append(Triple(subject=subject, predicate="located_in",
                                  object=_clean(m.group(1))))
        return triples

    elif verb_category == "owns":
        m = re.search(r'owns?\s+(.+)$', clause, re.I)
        if m:
            triples.append(Triple(subject=subject, predicate="owns",
                                  object=_clean(m.group(1))))
        return triples

    elif verb_category == "knows":
        m = re.search(r'knows?\s+(.+)$', clause, re.I)
        if m:
            triples.append(Triple(subject=subject, predicate="knows",
                                  object=_clean(m.group(1))))
        return triples

    elif verb_category == "likes":
        m = re.search(r'(?:likes?|loves?|enjoys?)\s+(.+)$', clause, re.I)
        if m:
            triples.append(Triple(subject=subject, predicate="likes",
                                  object=_clean(m.group(1))))
        return triples

    elif verb_category == "belongs_to":
        m = re.search(r'belongs?\s+to\s+(.+)$', clause, re.I)
        if m:
            triples.append(Triple(subject=subject, predicate="part_of",
                                  object=_clean(m.group(1))))
        return triples

    elif verb_category == "part_of":
        m = re.search(r'(?:is\s+)?part\s+of\s+(.+)$', clause, re.I)
        if m:
            triples.append(Triple(subject=subject, predicate="part_of",
                                  object=_clean(m.group(1))))
        return triples

    elif verb_category == "causes":
        m = re.search(r'causes?\s+(.+)$', clause, re.I)
        if m:
            triples.append(Triple(subject=subject, predicate="causes",
                                  object=_clean(m.group(1))))
        return triples

    elif verb_category == "contradicts":
        m = re.search(r'contradicts?\s+(.+)$', clause, re.I)
        if m:
            triples.append(Triple(subject=subject, predicate="contradicts",
                                  object=_clean(m.group(1))))
        return triples

    elif verb_category == "synonym_of":
        m = re.search(r'(?:is\s+the\s+same\s+as|means|equals?|is\s+equivalent\s+to)\s+(.+)$', clause, re.I)
        if m:
            triples.append(Triple(subject=subject, predicate="synonym_of",
                                  object=_clean(m.group(1))))
        return triples

    elif verb_category == "owned_by":
        m = re.search(r'is\s+owned\s+by\s+(.+)$', clause, re.I)
        if m:
            triples.append(Triple(subject=subject, predicate="owned_by",
                                  object=_clean(m.group(1))))
        return triples

    elif verb_category == "works_at":
        m = re.search(r'works?\s+(?:in|at|for)\s+(.+)$', clause, re.I)
        if m:
            triples.append(Triple(subject=subject, predicate="works_at",
                                  object=_clean(m.group(1))))
        return triples

    elif verb_category == "born_in":
        m = re.search(r'born\s+in\s+(.+)$', clause, re.I)
        if m:
            triples.append(Triple(subject=subject, predicate="born_in",
                                  object=_clean(m.group(1))))
        return triples

    elif verb_category == "uses":
        m = re.search(r'(?:uses?|used)\s+(.+)$', clause, re.I)
        if m:
            triples.append(Triple(subject=subject, predicate="uses",
                                  object=_clean(m.group(1))))
        return triples

    elif verb_category == "needs":
        m = re.search(r'(?:needs?|needed)\s+(.+)$', clause, re.I)
        if m:
            triples.append(Triple(subject=subject, predicate="requires",
                                  object=_clean(m.group(1))))
        return triples

    elif verb_category == "makes":
        m = re.search(r'(?:makes?|made|creates?|created|builds?|built|produces?|produced)\s+(.+)$', clause, re.I)
        if m:
            triples.append(Triple(subject=subject, predicate="creates",
                                  object=_clean(m.group(1))))
        return triples

    elif verb_category == "requires":
        m = re.search(r'(?:requires?|required)\s+(.+)$', clause, re.I)
        if m:
            triples.append(Triple(subject=subject, predicate="requires",
                                  object=_clean(m.group(1))))
        return triples

    elif verb_category == "prompted":
        m = re.search(r'(?:prompted|led\s+to|triggered)\s+(.+)$', clause, re.I)
        if m:
            triples.append(Triple(subject=subject, predicate="prompted",
                                  object=_clean(m.group(1))))
        return triples

    elif verb_category == "preserved":
        m = re.search(r'(?:preserved|preserves)\s+(.+)$', clause, re.I)
        if m:
            triples.append(Triple(subject=subject, predicate="preserved",
                                  object=_clean(m.group(1))))
        return triples

    elif verb_category == "occurred":
        m = re.search(r'(?:occurred|happened)(?:\s+(.+))?$', clause, re.I)
        obj = "yes"
        if m and m.group(1):
            cleaned_obj = _clean(m.group(1))
            if cleaned_obj:
                obj = cleaned_obj
        triples.append(Triple(subject=subject, predicate="occurred", object=obj))
        return triples

    elif verb_category == "involved":
        m = re.search(r'(?:involved|got\s+involved)(?:\s+(.+))?$', clause, re.I)
        obj = "yes"
        if m and m.group(1):
            cleaned_obj = _clean(m.group(1))
            if cleaned_obj:
                obj = cleaned_obj
        triples.append(Triple(subject=subject, predicate="involved", object=obj))
        return triples

    elif verb_category == "believes":
        m = re.search(r'(?:thinks?|believes?|feels?|reckons?|says?|said|claims?)\s+(.+)$', clause, re.I)
        if m:
            triples.append(Triple(subject=subject, predicate="believes",
                                  object=_clean(m.group(1))))
        return triples

    elif verb_category == "studies":
        m = re.search(r'(?:studies|studying|studied|majors?\s+in|enrolled?\s+in)\s+(.+)$', clause, re.I)
        if m:
            for part in _split_object_list(_clean(m.group(1))):
                if part:
                    triples.append(Triple(subject=subject, predicate="studies", object=part))
        return triples

    elif verb_category == "interested_in":
        m = re.search(r'(?:interested\s+in|passionate\s+about)\s+(.+)$', clause, re.I)
        if m:
            for part in _split_object_list(_clean(m.group(1))):
                if part:
                    triples.append(Triple(subject=subject, predicate="interested_in", object=part))
        return triples

    elif verb_category == "clashes_with":
        m = re.search(r'(?:clashes?\s+(?:with|over)|disagrees?\s+(?:with|on|over))\s+(.+)$', clause, re.I)
        if m:
            triples.append(Triple(subject=subject, predicate="clashes_with",
                                  object=_clean(m.group(1))))
        return triples

    elif verb_category == "pushes":
        m = re.search(r'pushes?\s+(.+)$', clause, re.I)
        if m:
            triples.append(Triple(subject=subject, predicate="pushes",
                                  object=_clean(m.group(1))))
        return triples

    elif verb_category == "spends_time":
        m = re.search(r'(?:spends?\s+(?:\w+\s+)?time)\s+(.+)$', clause, re.I)
        if m:
            triples.append(Triple(subject=subject, predicate="spends_time",
                                  object=_clean(m.group(1))))
        return triples

    return triples


def _find_first_verb(text: str) -> Optional[tuple[int, int, str]]:
    """
    Find the earliest main verb in the sentence.
    Returns (match_start, match_end, verb_category) or None.
    """
    best: Optional[tuple[int, int, str]] = None
    for pattern, category in _VERB_PATTERNS:
        m = pattern.search(text)
        if m:
            if best is None or m.start() < best[0]:
                best = (m.start(), m.end(), category)
    return best


def _split_compound_predicates(predicate_string: str) -> list[str]:
    """
    Split "is small and has 4 legs and a tail" into:
      ["is small", "has 4 legs and a tail"]

    Only splits where 'and' precedes a NEW main verb.
    Does NOT split "has legs and a tail" — that list-splitting happens in _parse_predicate_clause.
    """
    return [p.strip() for p in _COMPOUND_PREDICATE_RE.split(predicate_string) if p.strip()]


# ─────────────────────────────────────────────────────────────────────────────
# Pronoun resolution
# ─────────────────────────────────────────────────────────────────────────────

def resolve_pronouns(
    text: str,
    user_name: str,
    context_entity: str = "",
    active_entities: list[str] = None,
) -> str:
    """
    Resolve pronouns in-place before parsing.

    Mappings:
      I / I'm / me / my / we / our  → user_name
      he / she / it / they           → context_entity / active_entities[0] (if known)
    """
    # ── First-person ──────────────────────────────────────────────────────────
    text = re.sub(r"\bI'm\b",    f"{user_name} is",  text)
    text = re.sub(r"\bI've\b",   f"{user_name} has", text)
    text = re.sub(r"\bI'll\b",   f"{user_name} will", text)
    text = re.sub(r"\bwe're\b",  f"{user_name} is",  text, flags=re.I)
    text = re.sub(r"\bwe've\b",  f"{user_name} has", text, flags=re.I)
    text = re.sub(r'\bI\b',      user_name,           text)
    # "we" / "us" / "our" → user_name (first-person plural)
    text = re.sub(r'\bwe\b',     user_name, text, flags=re.I)
    text = re.sub(r'\bus\b',     user_name, text, flags=re.I)
    text = re.sub(r'\bour\b',    f"{user_name}'s", text, flags=re.I)
    # my → <user>'s
    text = re.sub(r'\bmy\b',     f"{user_name}'s", text, flags=re.I)
    text = re.sub(r'\bme\b',     user_name, text, flags=re.I)
    text = re.sub(r'\bmyself\b', user_name, text, flags=re.I)

    # ── Second-person (you/your/yourself) ─────────────────────────────────────
    text = re.sub(r"\byou're\b", f"__self__ is", text, flags=re.I)
    text = re.sub(r"\byou've\b", f"__self__ has", text, flags=re.I)
    text = re.sub(r"\byou'll\b", f"__self__ will", text, flags=re.I)
    text = re.sub(r"\byou\b",     "__self__", text, flags=re.I)
    text = re.sub(r"\byour\b",    "__self__'s", text, flags=re.I)
    text = re.sub(r"\byours\b",   "__self__'s", text, flags=re.I)
    text = re.sub(r"\byourself\b", "__self__", text, flags=re.I)

    # Resolve active entity first, fall back to context_entity
    target = ""
    if active_entities:
        target = active_entities[0]
    elif context_entity:
        target = context_entity

    # ── Third-person (only when context entity / active entity is known) ──────
    if target:
        text = re.sub(r"\b(?:he|she|it)\b",   target,            text, flags=re.I)
        text = re.sub(r"\b(?:he|she|it)'s\b", f"{target} is",    text, flags=re.I)
        text = re.sub(r"\b(?:him|her)\b",      target,            text, flags=re.I)
        text = re.sub(r"\b(?:his|its)\b",      f"{target}'s",     text, flags=re.I)
        text = re.sub(r"\bthey\b",             target,            text, flags=re.I)
        text = re.sub(r"\bthem\b",             target,            text, flags=re.I)
        text = re.sub(r"\btheir\b",            f"{target}'s",     text, flags=re.I)

    # ── Fix verb conjugation after substitution ───────────────────────────────
    # "Travis am a X" → "Travis is a X"  (I am → Travis am → Travis is)
    text = re.sub(
        r'\b(' + re.escape(user_name) + r')\s+am\b',
        r'\1 is', text, flags=re.I,
    )
    # "Travis currently live in" → "Travis currently lives in"
    text = re.sub(
        r'\b(' + re.escape(user_name) + r')\s+(currently\s+)?live\b',
        lambda m: f"{m.group(1)} {m.group(2) or ''}lives",
        text, flags=re.I,
    )
    text = re.sub(r'\s{2,}', ' ', text).strip()
    return text


# Leading adverbs / temporal markers that should be stripped from subjects
_LEADING_ADVERBS_RE = re.compile(
    r'^(?:now|then|still|currently|already|soon|today|lately|eventually|finally|previously|before|after)\s+',
    re.I,
)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def check_pronoun_ambiguity(text: str, user_name: str, target: str) -> tuple[float, Optional[str], Optional[str]]:
    """
    Check if a pronoun in the text is ambiguous, meaning it probably refers to a noun
    phrase within the sentence itself rather than the external context target.
    Returns (confidence, pronoun_found, referent_candidate).
    """
    pronoun_match = re.search(r'\b(he|she|it|they|him|her|them|his|its|their)\b', text, re.I)
    if not pronoun_match:
        return 1.0, None, None

    pronoun = pronoun_match.group(1).lower()
    is_plural_pronoun = pronoun in ("they", "them", "their")
    is_neuter_singular = pronoun in ("it", "its")
    is_target_human_singular = (target == user_name or target.lower() in ("travis", "user"))

    text_before = text[:pronoun_match.start()].strip()
    words = [w.strip(".,;:!?") for w in text_before.split() if w.strip(".,;:!?")]
    
    plural_candidates = []
    singular_candidates = []
    
    for w in words:
        wl = w.lower()
        if wl in ("is", "has", "was", "its", "us", "this", "thus", "class", "yes", "always", "sometimes", "as"):
            continue
        if wl.endswith("s") and len(wl) > 3:
            plural_candidates.append(w)
        elif len(wl) >= 2 and w[0].isalpha():
            if wl not in ("a", "an", "the", "some", "any", "no", "i", "you", "he", "she", "it", "my", "your", "his", "her", "have", "had", "do", "does", "did", "go", "went", "get", "got"):
                singular_candidates.append(w)

    if is_plural_pronoun:
        if is_target_human_singular and plural_candidates:
            candidate = plural_candidates[-1]
            m = re.search(r'\b(?:(?:a|an|the|some|any|many|other|all|these|those)\s+)?(?:[a-zA-Z]+\s+)?' + re.escape(candidate) + r'\b', text_before, re.I)
            referent = m.group(0) if m else candidate
            referent = re.sub(r'^(?:some|any|many|other|all|these|those|a|an|the)\s+', '', referent, flags=re.I).strip()
            return 0.5, pronoun, referent

    if is_neuter_singular:
        if is_target_human_singular and singular_candidates:
            candidate = singular_candidates[-1]
            m = re.search(r'\b(?:(?:a|an|the|this|that|some|any)\s+)?(?:[a-zA-Z]+\s+)?' + re.escape(candidate) + r'\b', text_before, re.I)
            referent = m.group(0) if m else candidate
            referent = re.sub(r'^(?:some|any|this|that|a|an|the)\s+', '', referent, flags=re.I).strip()
            return 0.5, pronoun, referent

    return 1.0, None, None


def parse_statement(
    text: str,
    user_name: str = "User",
    context_entity: str = "",
    active_entities: list[str] = None,
) -> list[Triple]:
    """
    Parse a single natural-language statement into a list of graph triples.

    Args:
        text:           The raw statement (single sentence / claim).
        user_name:      Who "I" refers to (for pronoun resolution).
        context_entity: The entity most recently discussed (for he/she/it resolution).
        active_entities: Ephemeral list of active entities for pronoun resolution.

    Returns:
        List of Triple objects.  May be empty if the statement cannot be parsed.
    """
    # 1. Normalize whitespace and strip trailing punctuation
    text = re.sub(r'\s+', ' ', text).strip().rstrip(".,;:!?\"'")
    if not text:
        return []

    # Normalize age pattern before any parsing
    # e.g. "19 years old", "19-year-old", "19 year old"
    text = re.sub(r'\b(\d+)\s*(?:years?\s*old|-year-old|year\s+old|years\s+old)\b', r'\1_year_old', text, flags=re.I)
    # Also normalize trailing numbers after is/are/was/were (e.g. "Connor is 19")
    text = re.sub(r'\b(is|are|was|were)\s+(\d+)\b', r'\1 \2_year_old', text, flags=re.I)

    target = ""
    if active_entities:
        target = active_entities[0]
    elif context_entity:
        target = context_entity

    amb_conf, amb_pronoun, amb_ref = check_pronoun_ambiguity(text, user_name, target)

    # 2. Resolve pronouns
    text = resolve_pronouns(text, user_name, context_entity, active_entities)

    # 2b. Check for possessive attribute patterns:
    # "X's Y is Z"
    poss1 = re.match(r'^\s*(.+?)\'s\s+([a-zA-Z\s]+?)\s+(?:is|are|was|were)\s+(.+)$', text, re.I)
    if poss1:
        subj = poss1.group(1).strip()
        pred = poss1.group(2).strip().lower().replace(" ", "_")
        obj = poss1.group(3).strip()
        if pred == "name":
            # Decompose name assignment for possessive subjects (e.g., "Travis's dog's name is Chance")
            m_poss = re.match(r'^(.+?)\'s\s+(.+)$', subj, re.I)
            if m_poss:
                owner = _clean(m_poss.group(1))
                concept = _singularize(_clean(m_poss.group(2)))
                core_subj = _clean(obj)
                if is_valid_subject(owner) and is_valid_subject(core_subj):
                    result = [Triple(subject=core_subj, predicate="is_a", object=concept)]
                    if concept.lower() in ("dog", "cat", "pet", "animal", "puppy", "kitten"):
                        result.append(Triple(subject=owner, predicate="owns", object=core_subj))
                    else:
                        result.append(Triple(subject=owner, predicate="knows", object=core_subj))
                    return result
        # Map color values to "color" predicate
        if pred == "color" or obj.lower() in ("red", "blue", "green", "yellow", "orange", "purple", "pink", "brown", "black", "white", "gray", "grey", "golden", "silver", "dark", "pale", "bright"):
            pred = "color"
        return [Triple(subject=subj, predicate=pred, object=obj)]

    # "the Y of X is Z"
    poss2 = re.match(r'^\s*(?:the\s+)?([a-zA-Z\s]+?)\s+of\s+(.+?)\s+(?:is|are|was|were)\s+(.+)$', text, re.I)
    if poss2:
        pred = poss2.group(1).strip().lower().replace(" ", "_")
        subj = poss2.group(2).strip()
        obj = poss2.group(3).strip()
        if pred == "name":
            m_poss = re.match(r'^(.+?)\'s\s+(.+)$', subj, re.I)
            if m_poss:
                owner = _clean(m_poss.group(1))
                concept = _singularize(_clean(m_poss.group(2)))
                core_subj = _clean(obj)
                if is_valid_subject(owner) and is_valid_subject(core_subj):
                    result = [Triple(subject=core_subj, predicate="is_a", object=concept)]
                    if concept.lower() in ("dog", "cat", "pet", "animal", "puppy", "kitten"):
                        result.append(Triple(subject=owner, predicate="owns", object=core_subj))
                    else:
                        result.append(Triple(subject=owner, predicate="knows", object=core_subj))
                    return result
        if pred == "color" or obj.lower() in ("red", "blue", "green", "yellow", "orange", "purple", "pink", "brown", "black", "white", "gray", "grey", "golden", "silver", "dark", "pale", "bright"):
            pred = "color"
        return [Triple(subject=subj, predicate=pred, object=obj)]

    # 3. Remove common teaching prefixes ("remember that", "learn:", etc.)
    text = re.sub(
        r'^(?:remember\s+that\s+|learn\s*[:\s]\s*|learn\s+that\s+|'
        r'note\s+that\s+|know\s+that\s+|store\s*[:\s]\s*|'
        r'yes[,\s]+|yeah[,\s]+|ok[,\s]+|so[,\s]+|well[,\s]+)',
        '',
        text, flags=re.I,
    ).strip()

    # 3b. Special compound patterns that require argument-structure parsing
    #     before the generic verb-first split.

    # "X got Y from the pound/shelter (in Z)"
    m_adopt = re.match(
        r'^(.+?)\s+got\s+(.+?)\s+from\s+(?:the\s+)?(?:pound|shelter|animal\s+shelter)(?:\s+in\s+(.+))?$',
        text, re.I,
    )
    if m_adopt:
        owner   = _clean(m_adopt.group(1))
        adoptee = _clean(m_adopt.group(2))
        loc     = _clean(m_adopt.group(3)) if m_adopt.group(3) else None
        result: list[Triple] = []
        if is_valid_subject(owner) and is_valid_subject(adoptee):
            result.append(Triple(subject=owner,   predicate="owns",          object=adoptee))
            result.append(Triple(subject=adoptee, predicate="adopted_from",  object="animal shelter"))
            if loc:
                result.append(Triple(subject=adoptee, predicate="origin_location", object=loc))
        return [t for t in result if t.is_valid()]

    # "X adopted Y (from the shelter/pound) (in Z)" — active voice only
    m_adopted = re.match(
        r'^(.+?)\s+adopted\s+(.+?)(?:\s+from\s+(?:the\s+)?(?:pound|shelter|animal\s+shelter))?(?:\s+in\s+(.+))?$',
        text, re.I,
    )
    # Reject passive constructions: "Chance was adopted in Oklahoma"
    # (group 1 ends with was/were/has/have been → passive voice)
    _is_passive = m_adopted and re.search(r'\b(?:was|were|has\s+been|have\s+been)\s*$',
                                          m_adopted.group(1), re.I)
    if m_adopted and m_adopted.group(2).strip() and not _is_passive:
        owner   = _clean(m_adopted.group(1))
        adoptee = _clean(m_adopted.group(2))
        loc     = _clean(m_adopted.group(3)) if m_adopted.group(3) else None
        result = []
        if is_valid_subject(owner) and is_valid_subject(adoptee):
            result.append(Triple(subject=owner,   predicate="owns",         object=adoptee))
            result.append(Triple(subject=adoptee, predicate="adopted_from", object="animal shelter"))
            if loc:
                result.append(Triple(subject=adoptee, predicate="origin_location", object=loc))
        return [t for t in result if t.is_valid()]

    # 4. Find the first main verb to locate the subject boundary
    verb_hit = _find_first_verb(text)
    if verb_hit is None:
        return []

    verb_start, verb_end, first_verb_category = verb_hit

    # Everything before the verb = subject
    raw_subject = text[:verb_start].strip()
    # Strip leading temporal adverbs: "Now we live" → "Travis live"
    raw_subject = _LEADING_ADVERBS_RE.sub("", raw_subject).strip()
    subject = _clean(_strip_article(raw_subject))
    
    # Check for possessive compound subject: "Travis's friend Brandon"
    aux_triples = []
    poss_subj_match = re.match(r'^([a-zA-Z0-9_-]+)\'s\s+([a-zA-Z]+)\s+([a-zA-Z0-9_-]+)$', subject, re.I)
    if poss_subj_match:
        owner = poss_subj_match.group(1).strip()
        rel_noun = _singularize(poss_subj_match.group(2).strip().lower())
        core_subj = poss_subj_match.group(3).strip()
        
        # Core subject becomes the named entity
        subject = core_subj
        
        # Generate auxiliary triples if valid subjects
        if is_valid_subject(owner) and is_valid_subject(core_subj):
            aux_triples.append(Triple(subject=core_subj, predicate="is_a", object=rel_noun))
            if rel_noun in ("dog", "cat", "pet", "animal", "puppy", "kitten"):
                aux_triples.append(Triple(subject=owner, predicate="owns", object=core_subj))
            else:
                aux_triples.append(Triple(subject=owner, predicate="knows", object=core_subj))
    else:
        # Singularize lowercase single-word subjects ("dogs" → "dog")
        if " " not in subject:
            subject = _singularize(subject)
            
    if not subject or not is_valid_subject(subject):
        return []

    # 5. The remainder (from verb start) = predicate string(s)
    predicate_string = text[verb_start:].strip()

    # 6. Split compound predicate: "is small and has 4 legs and a tail"
    #    → ["is small", "has 4 legs and a tail"]
    clauses = _split_compound_predicates(predicate_string)
    if not clauses:
        clauses = [predicate_string]

    # 7. Parse each clause into triples
    all_triples: list[Triple] = []
    for clause in clauses:
        # Re-detect verb category for this specific clause
        hit = _find_first_verb(clause)
        if hit is None:
            # Clause has no recognizable verb — skip
            continue
        _, _, verb_cat = hit
        triples = _parse_predicate_clause(subject, clause, verb_cat)
        all_triples.extend(triples)

    # 8. Filter: remove invalid or degenerate triples
    valid = [
        t for t in all_triples
        if t.is_valid()
        and is_valid_subject(t.subject)
        and t.object
        and len(t.object.strip()) >= 2
    ]
    
    # Add auxiliary triples
    for t in aux_triples:
        if t.is_valid() and is_valid_subject(t.subject) and t.object and len(t.object.strip()) >= 2:
            valid.append(t)
            
    if amb_conf < 0.75:
        for t in valid:
            t.confidence = amb_conf
            t.ambiguous_pronoun = amb_pronoun
            t.potential_referent = amb_ref
    return valid


_THIRD_PERSON_PRONOUNS_LC: frozenset[str] = frozenset({
    "he", "she", "it", "they", "him", "her", "them", "his", "its", "their",
})

# Subordinating conjunctions that introduce a new dependent clause.
# Splitting here prevents the object of the first clause bleeding into the
# subject position of the second clause (e.g. "lot of potential" becoming a
# subject node in the graph).
_SUBORD_CONJ_SPLIT_RE = re.compile(
    r'\s*,?\s*\b(?:even\s+though|although|though|whereas|while|since|'
    r'because|which|who(?:m|se)?\s+(?:is|are|was|were|has|have)|'
    r'but\s+(?:he|she|it|they|travis|connor|\w+\s+(?:is|are|was|were)))\b\s*',
    re.I,
)


def parse_multi_sentence(
    text: str,
    user_name: str = "User",
    context_entity: str = "",
    active_entities: list[str] = None,
) -> list[Triple]:
    """
    Parse a multi-sentence input into triples.

    Two layers of splitting:
      1. Hard sentence boundaries (.!?;)
      2. Subordinating-conjunction clause boundaries within each sentence

    Each clause is parsed with its own subject context so that objects from
    one clause never become the subject of the next.
    """
    sentences = re.split(r'[.!?;]+\s*', text)
    all_triples: list[Triple] = []
    current_context = context_entity

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue

        # ── Detect the sentence's own primary subject ─────────────────────────
        # This anchors within-sentence pronoun resolution (his/her/him) to the
        # sentence's named subject rather than to a stale external context or a
        # previously extracted object node.
        words = sent.split()
        first_tok = words[0].rstrip(".,;:!?") if words else ""
        first_tok_lower = first_tok.lower()

        if first_tok_lower in _THIRD_PERSON_PRONOUNS_LC:
            # Pronoun-led sentence — use carried context for both resolution and subject
            sent_context = current_context
            sentence_subject = current_context
        else:
            # Explicit-subject sentence — never inherit external context
            sent_context = ""
            if first_tok and first_tok[0].isupper() and first_tok_lower not in _INVALID_SUBJECTS:
                sentence_subject = first_tok
            elif first_tok_lower in ("i", "me", "my"):
                sentence_subject = user_name
            else:
                sentence_subject = ""

        # Pass sentence_subject as the *first* active entity so that
        # resolve_pronouns uses it for he/she/his/her/him within this sentence.
        if sentence_subject:
            sent_active = [sentence_subject] + (list(active_entities) if active_entities else [])
        else:
            sent_active = list(active_entities) if active_entities else None

        # ── Split at subordinating conjunctions ───────────────────────────────
        sub_clauses = _SUBORD_CONJ_SPLIT_RE.split(sent)
        if not sub_clauses or (len(sub_clauses) == 1 and not sub_clauses[0].strip()):
            sub_clauses = [sent]

        sentence_triples: list[Triple] = []

        for clause in sub_clauses:
            clause = clause.strip()
            if not clause:
                continue

            # If the sub-clause has no valid subject (starts with a bare verb,
            # article, or continuation word), prepend the sentence subject so
            # the parser can still extract a well-formed triple.
            clause_words = clause.split()
            clause_first = clause_words[0].rstrip(".,;:!?") if clause_words else ""
            clause_first_lower = clause_first.lower()

            is_subjectless = (
                clause_first_lower in _INVALID_SUBJECTS
                or (
                    clause_first_lower not in _THIRD_PERSON_PRONOUNS_LC
                    and clause_first_lower not in ("i",)
                    and clause_first
                    and not clause_first[0].isupper()
                )
            )
            if is_subjectless and sentence_subject:
                clause_to_parse = f"{sentence_subject} {clause}"
            else:
                clause_to_parse = clause

            # Pronoun context for this sub-clause: always the sentence subject
            clause_context = sentence_subject if sentence_subject else sent_context

            t = parse_statement(clause_to_parse, user_name, clause_context, sent_active)
            sentence_triples.extend(t)

        # ── Fallback: never silently drop a sentence ──────────────────────────
        # If the sentence produced zero triples, store it as a raw memory
        # observation so complex/reported-speech clauses aren't lost.
        if not sentence_triples and len(sent.strip()) > 8:
            fallback_subj = sentence_subject or current_context or user_name
            if is_valid_subject(fallback_subj):
                sentence_triples.append(Triple(
                    subject=fallback_subj,
                    predicate="memory",
                    object=sent.strip(),
                    confidence=0.5,
                ))

        all_triples.extend(sentence_triples)

        # ── Update carried context ────────────────────────────────────────────
        # Only promote a clean single-word proper noun, never a compound phrase.
        for t in sentence_triples:
            s = t.subject
            if s and s[0].isupper() and s != user_name and " " not in s and len(s) >= 2:
                current_context = s
                break

    return all_triples


def can_convert_to_graph(
    text: str,
    user_name: str = "User",
    context_entity: str = "",
    active_entities: list[str] = None,
) -> bool:
    """
    Return True if the statement can be represented as structured graph triples.
    Used as a gate before creating unstructured memory nodes.
    """
    triples = parse_statement(text, user_name, context_entity, active_entities)
    return len(triples) > 0
