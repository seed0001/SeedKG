# The Learning Pipeline: From Language to Graph
### How Natural Language Statements Become Typed, Linked Knowledge Nodes

---

## Overview

When you type `"Chance is a white pitbull from Oklahoma"`, a seven-step pipeline transforms that sentence into a permanent, queryable structure in the knowledge vault. Nothing is stored until the statement has been decomposed into atomic, typed pieces. This document traces every step.

---

## Step 0: Routing Classification

Before the learning pipeline touches anything, the routing layer in `src/routing.py` classifies the input.

**Question safety gate** runs first. If the input ends with `?` or starts with an interrogative word (`who`, `what`, `where`, `when`, `why`, `how`, `does`, `do`, `is`, `are`, `can`, `could`, `will`, `would`, `should`), it is classified as `QUESTION` and routed to the read-only reasoning pipeline. This prevents `"Does Travis own a dog?"` from being written to the graph as a fact.

After the safety gate, teaching statements are classified as:

| Route | Trigger | Handler |
|---|---|---|
| `BEHAVIOR_UPDATE` | `always`, `never`, `you should`, `when you` | BehaviorModel |
| `SELF_TEACH` | `"your name is"`, `"you are a"` | SelfModel |
| `USER_UPDATE` | `"my name is"`, `"I live in"` | UserModel + LearningEngine |
| `KNOWLEDGE` | NLP parser confirms structure extractable | LearningEngine |

Only `KNOWLEDGE` and `USER_UPDATE` inputs enter the learning pipeline below.

---

## Step 1: Pronoun Resolution

`src/nlp_parser.py` resolves all first-person and second-person pronouns before any parsing begins.

| Pronoun | Resolved to |
|---|---|
| `I`, `me`, `my`, `we`, `our` | Current user's name (from UserModel) |
| `you`, `your` | `__self__` (assistant identity token) |
| `he`, `she`, `it`, `him`, `her`, `his`, `its` | Sentence's own primary subject first; then `context_entity` from previous sentence |

**Example:**
```
Input:   "Chance is a dog. He is sweet."
Step 1:  "Chance is a dog. Chance is sweet."
         (he → Chance, anchored to sentence's own subject)
```

**Sentence-anchored resolution** is critical: within-sentence pronouns like `his` always resolve to the sentence's own named subject, not a stale entity from a prior sentence. This prevents `"Connor spends his free time on music"` from bleeding `his` into whatever entity was last mentioned.

---

## Step 2: Teaching Prefix Stripping

Explicit teaching prefixes are stripped so they don't interfere with subject detection:

```
"Remember that Chance is a pitbull"  →  "Chance is a pitbull"
"Learn: dogs are mammals"            →  "dogs are mammals"
"Note that Travis lives in Alabama"  →  "Travis lives in Alabama"
```

---

## Step 3: Subordinating Conjunction Splitting

Sentences are split at subordinating conjunctions before triple extraction. This prevents clause bleed — where the object of one clause becomes the subject of the next.

Conjunctions: `even though`, `although`, `because`, `while`, `which`, `who`, `that`, `if`, `when`, `since`, `unless`, `until`

**Example:**
```
Input: "Travis thinks Connor has potential even though they clash"
Split: ["Travis thinks Connor has potential", "they clash"]
Result: Two independent parse passes, each with its own subject anchor
```

Without this split, `"a lot of potential"` could become the subject of the second clause — producing nonsensical edges like `"lot of potential --clashes_with--> academics"`.

---

## Step 4: Subject Extraction and Verb Detection

For each clause, the parser identifies the **main verb** and extracts the **subject** from everything to its left.

The verb is matched against a category table:

| Verb category | Trigger words | Predicate emitted |
|---|---|---|
| `is_a / attribute` | `is`, `are`, `was`, `were`, `am` | `is_a`, `attribute`, `color`, `marking` |
| `has_a` | `has`, `have` | `has_a` or `owns` (for animate/vehicle objects) |
| `owns` | `owns`, `own` | `owns` |
| `lives_in` | `lives in`, `resides in`, `based in` | `lives_in` / `located_in` |
| `believes` | `thinks`, `believes`, `feels`, `says`, `claims` | `believes` |
| `studies` | `studies`, `studying`, `majors in` | `studies` |
| `interested_in` | `interested in`, `passionate about` | `interested_in` |
| `clashes_with` | `clashes with`, `disagrees with/over` | `clashes_with` |
| `spends_time` | `spends (adj?) time` | `spends_time` |
| `likes` | `likes`, `loves`, `enjoys` | `likes` |
| `origin` | `comes from`, `is from` | `origin` |
| `adopted_from` | `was adopted in/from` | `adopted_from`, `origin_location` |
| `works_at` | `works in/at/for` | `works_at` |
| `creates` | `makes`, `creates`, `builds` | `creates` |

---

## Step 5: Triple Extraction

Each clause is decomposed into one or more `(subject, predicate, object)` triples.

### Compound predicate splitting

`"Chance is small and has 4 legs and a tail"` splits at verb boundaries:

```
Clause 1: "is small"       → (Chance, attribute, small)
Clause 2: "has 4 legs"     → (Chance, has_a, 4 legs)
Clause 3: "has a tail"     → (Chance, has_a, tail)
```

### Adjective+noun decomposition

When the object is a noun phrase like `"a white pitbull"`, the parser checks each word against a 150-word adjective vocabulary (plus adjectival suffix patterns: `-ful`, `-less`, `-ous`, `-ive`, `-ish`, `-able`, `-ible`). Adjectives become `attribute` edges; the noun becomes the `is_a` target:

```
"Chance is a white pitbull"
→ (Chance, is_a, pitbull)
→ (Chance, attribute, white)
```

### Compound object splitting

Multiple objects in a `has_a` clause become separate triples:

```
"a dog has fins, fur, and four legs"
→ (dog, has_a, fins)
→ (dog, has_a, fur)
→ (dog, has_a, four legs)
```

### Compound adoption statement

Complex multi-fact sentences produce multiple triples:

```
"I got him from the pound in Oklahoma"  (Chance is context entity)
→ (Travis, owns, Chance)
→ (Chance, adopted_from, animal shelter)
→ (Chance, origin_location, Oklahoma)
```

---

## Step 6: Memory Gate

Before any graph writes occur, `can_convert_to_graph()` evaluates whether the statement produced valid structured triples. If it did, the triples go to graph insertion. If it returned zero triples — because the statement was too ambiguous or complex to parse — a raw **memory node** is created instead:

```
Node type: memory
Name: "Observation__<sanitized statement>"
Content: raw text
```

Additionally, `parse_multi_sentence()` emits a `(subject, memory, raw_text)` fallback triple for any individual sentence within a multi-sentence input that produced no structured triples — ensuring nothing is silently discarded.

---

## Step 7: Graph Insertion (LearningEngine)

`src/learning_engine.py` receives the list of triples and writes them to the knowledge graph and vault.

### Node creation

For each triple subject and object, the engine:
1. Looks for an existing node with a matching name (case-insensitive)
2. If found: strengthens the existing node's confidence (`old + (1 - old) × 0.1`)
3. If not found: creates a new node at confidence 0.9

Node types are determined by context:
- Proper nouns → `entity`
- Common nouns → `concept`
- Raw text fallback → `memory`

### Edge creation

Each triple becomes a typed, confidence-weighted directed edge in the NetworkX DiGraph:

```
Chance --is_a--> pitbull      (confidence: 0.9)
Chance --attribute--> white   (confidence: 0.9)
```

**Edge guard:** `add_edge()` will not let a generic `related_to` edge overwrite an existing typed semantic edge. Typed edges always win.

### Correction protocol

If the user prefixes with `"Actually,"` or `"Correction:"`, the existing edges of the same relation type are **demoted** (confidence × 0.2) rather than deleted. The original value is preserved in the node's `history` list. The corrected value is added at 0.95 confidence.

```
Original:   Chance --is_a--> pitbull    (0.9)
Correction: "Actually, Chance is a Lab"
Result:     Chance --is_a--> pitbull    (0.18)  ← demoted, preserved
            Chance --is_a--> Lab        (0.95)  ← new
```

### Vault persistence

After graph insertion, `VaultManager` writes each new or updated node to its `.md` file in the appropriate vault subdirectory (`vault/entities/`, `vault/concepts/`, `vault/memories/`). The file contains full YAML frontmatter (id, name, type, confidence, tags, timestamps, relationships, history).

---

## Full Example Trace

**Input:** `"Chance is a white pitbull. I got him from the pound in Oklahoma."`

**After routing:** `KNOWLEDGE`

**Sentence 1:** `"Chance is a white pitbull"`
- Pronoun resolution: no pronouns
- Verb: `is` → `is_a / attribute` category
- Object: `a white pitbull`
  - `white` → adjective vocabulary match → `attribute` edge
  - `pitbull` → noun → `is_a` edge
- Triples: `(Chance, is_a, pitbull)`, `(Chance, attribute, white)`

**Sentence 2:** `"I got him from the pound in Oklahoma"`
- Context entity from sentence 1: `Chance` (single-word proper noun promoted)
- Pronoun resolution: `I → Travis`, `him → Chance`
- Becomes: `"Travis got Chance from the pound in Oklahoma"`
- Verb: `got from` → adoption pattern
- Triples: `(Travis, owns, Chance)`, `(Chance, adopted_from, animal shelter)`, `(Chance, origin_location, Oklahoma)`

**Graph writes:**
```
Nodes created: Chance, pitbull, white, Travis, animal shelter, Oklahoma
Edges created:
  Chance --is_a--> pitbull
  Chance --attribute--> white
  Travis --owns--> Chance
  Chance --adopted_from--> animal shelter
  Chance --origin_location--> Oklahoma
```

**Vault files written:**
```
vault/entities/Chance.md
vault/concepts/pitbull.md
vault/entities/Travis.md
vault/entities/Oklahoma.md
vault/concepts/animal_shelter.md
```

**Points awarded:** +10 per node, +5 per edge → gamification update

---

## Multi-Sentence Context Carry

When processing a paragraph, `parse_multi_sentence()` carries a **context entity** across sentence boundaries for pronoun resolution. Only a **clean single-word proper noun** is ever promoted as context — compound object phrases like `"lot of potential"` or `"black spots"` are never promoted, preventing them from becoming the subject of the next sentence.

This means pronoun resolution is accurate across a conversation:
```
"Chance is a dog."           → context_entity = "Chance"
"He is sweet and energetic." → he → Chance (carried context)
"Travis loves him."          → him → Chance (still Chance)
"She said he's well-trained."→ she → unknown (no female entity in context)
```
