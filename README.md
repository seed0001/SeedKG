# Cognitive Architecture
### A Transparent, Inspectable Knowledge Graph System

> **Core premise:** Intelligence should not be locked inside model weights. Every fact the system knows, every relationship it has learned, every inference it draws, and every piece of evidence that shaped a response should exist as an explicit, inspectable, human-readable structure — not a black box.

---

## Table of Contents

1. [What This Is](#what-this-is)
2. [Philosophy](#philosophy)
3. [Architecture Overview](#architecture-overview)
4. [The Four Memory Domains](#the-four-memory-domains)
5. [Component Breakdown](#component-breakdown)
6. [Installation](#installation)
7. [Running the System](#running-the-system)
8. [Web UI Guide](#web-ui-guide)
9. [CLI Guide](#cli-guide)
10. [The Knowledge Graph](#the-knowledge-graph)
11. [Teaching the System](#teaching-the-system)
12. [The NLP Parser](#the-nlp-parser)
13. [The Inference Engine](#the-inference-engine)
14. [The Evidence Packet](#the-evidence-packet)
15. [Prediction Engines](#prediction-engines)
16. [Curiosity & Goal Engine](#curiosity--goal-engine)
17. [Social & Persona Systems](#social--persona-systems)
18. [Gamification](#gamification)
19. [Vault File Format](#vault-file-format)
20. [API Reference](#api-reference)
21. [Project Structure](#project-structure)
22. [Troubleshooting](#troubleshooting)

---

## What This Is

A Python-based cognitive system that uses an **Obsidian markdown vault** as its primary knowledge store. Instead of relying on a language model's weights to remember facts, this system stores knowledge explicitly as typed, linked graph nodes — entities, concepts, memories, rules, and behaviors — all readable in any text editor or the Obsidian app.

When you ask a question, the system:
1. Searches the graph for relevant nodes
2. Follows typed relationships to expand context
3. Runs the **deterministic inference engine** to derive new facts from existing graph relationships
4. Assembles a fully inspectable **Evidence Packet** showing every retrieved node, every edge traversed, and every inference drawn
5. Passes only that evidence packet to the prediction engine (LLM or template)
6. Returns a response traceable back to specific vault nodes

When you teach the system something new, the **NLP parser** decomposes the statement into normalized triples before any graph insertion occurs.

---

## The Four Memory Domains

A core architectural principle of this system is that **different kinds of knowledge must never share retrieval priority**. The system enforces four completely isolated memory domains:

| Domain | File | What it stores | Accessed by |
|---|---|---|---|
| **Knowledge Graph** | `vault/entities/`, `vault/concepts/`, `vault/memories/` | Facts about the world — who people are, relationships between things, observed truths | `RetrievalEngine`, `InferenceEngine` |
| **Self Model** | `vault/meta/self_model.json` | The assistant's own identity — name, version, creator, purpose, role | `SelfModel` only; never indexed |
| **User Model** | `vault/meta/user_model.json` | Who the user is — name, preferences | `SocialModel` only; never indexed |
| **Conversation State** | In-memory only (reset on restart) | What is happening right now — turn count, last topic, interaction history | `SocialResponder` |

**Why isolation matters:** If these domains shared retrieval, a query like `"who are you?"` could surface facts about the user, or a social greeting could pollute the knowledge graph. The routing layer enforces strict domain separation before any retrieval occurs.

---

## Philosophy

### Knowledge lives in the graph, not the model

| Traditional LLM | This System |
|---|---|
| Knowledge in weights | Knowledge in vault notes |
| Memory: opaque | Memory: readable markdown |
| Reasoning: hidden | Reasoning: explicit inference chain |
| Learning: fine-tuning | Learning: graph node creation |
| Model-dependent | Model-replaceable |

### Every response is traceable

Before the prediction engine sees anything, the system builds an **Evidence Packet** — a structured record answering:

- *What was retrieved?* — every node pulled from the graph
- *Why was it retrieved?* — the retrieval method and score
- *What relationships were traversed?* — every edge followed, with confidence
- *What was derived by inference?* — transitive facts, inherited attributes
- *What influenced the response?* — confidence-weighted sources

### The prediction engine is replaceable

The LLM's job is **communication**, not memory. Swap Template → OpenRouter → Claude without losing a single learned fact, relationship, or preference. They all live in the vault.

### The bottleneck is translation, not reasoning

The system's intelligence is limited by how accurately natural language maps to graph structure. A well-populated graph with clean typed relationships will always outperform a poorly-populated one regardless of which LLM sits at the end of the pipeline. The NLP parser and inference engine exist to make that translation as faithful as possible.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                        User Input                           │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│              Input Classification / Routing                 │
│  • Questions detected FIRST (before any teaching logic)     │
│  • Routes: SOCIAL, QUESTION, KNOWLEDGE,                     │
│    SELF_TEACH, USER_UPDATE, BEHAVIOR_UPDATE, COMMAND        │
└───────────┬──────────────────────────────────────┬──────────┘
            │                                      │
   [KNOWLEDGE]                             [QUESTION / QUERY]
            │                                      │
            ▼                                      ▼
┌──────────────────────┐              ┌────────────────────────┐
│   NLP Parser         │              │  Retrieval Engine      │
│                      │              │  TF-IDF + name + tag   │
│ Converts language    │              │  → seed notes          │
│ into normalized      │              └──────────┬─────────────┘
│ triples:             │                         │
│  • Pronouns resolved │                         ▼
│  • Compounds split   │              ┌────────────────────────┐
│  • Adj+noun decoded  │              │  Context Expander      │
│  • Multi-claim aware │              │  BFS from seed nodes   │
└──────────┬───────────┘              └──────────┬─────────────┘
           │                                     │
           ▼                                     ▼
┌──────────────────────┐              ┌────────────────────────┐
│  Learning Engine     │              │  Inference Engine      │
│  Triples → nodes     │              │  Derives new facts:    │
│  + typed edges       │              │  • Transitive is_a     │
│  Memory gate:        │              │  • Attr inheritance    │
│  structured first,   │              │  • has_a inheritance   │
│  blob only if needed │              │  • Synonym propagation │
└──────────────────────┘              └──────────┬─────────────┘
                                                 │
                                                 ▼
                                      ┌────────────────────────┐
                                      │  Evidence Packet       │
                                      │  Builder               │
                                      │  Retrieved + derived   │
                                      │  facts assembled       │
                                      └──────────┬─────────────┘
                                                 │
                                                 ▼
                                      ┌────────────────────────┐
                                      │  Prediction Engine     │
                                      │  (replaceable)         │
                                      │  Template / OpenRouter │
                                      │  / Anthropic           │
                                      └──────────┬─────────────┘
                                                 │
                                                 ▼
                                      ┌────────────────────────┐
                                      │  Response +            │
                                      │  ProcessingTrace       │
                                      │  + Gamification update │
                                      └────────────────────────┘
```

---

## Component Breakdown

### `src/nlp_parser.py` — NLP Triple Parser *(primary translation layer)*

Converts natural language statements into normalized `(subject, predicate, object)` triples before any graph insertion occurs. This is the component that was identified as the primary bottleneck — it replaces the old single-regex approach.

**What it handles:**

| Input | Output triples |
|---|---|
| `"cat is small and has 4 legs and a tail"` | `(cat, attribute, small)` `(cat, has_a, 4 legs)` `(cat, has_a, tail)` |
| `"Chance is a white pitbull"` | `(Chance, is_a, pitbull)` `(Chance, attribute, white)` |
| `"humans come from earth"` | `(humans, origin, earth)` |
| `"I live in Alabama"` | `(Travis, lives_in, Alabama)` |
| `"I got him from the pound in Oklahoma"` | `(Travis, owns, Chance)` `(Chance, adopted_from, animal shelter)` `(Chance, origin_location, Oklahoma)` |
| `"Chance was adopted in Oklahoma"` | `(Chance, adopted_from, animal shelter)` `(Chance, origin_location, Oklahoma)` |
| `"Connor is studying computer science"` | `(Connor, studies, computer science)` |
| `"Connor is interested in game development and audio programming"` | `(Connor, interested_in, game development)` `(Connor, interested_in, audio programming)` |
| `"Travis thinks Connor has a lot of potential"` | `(Travis, believes, Connor has a lot of potential)` |
| `"Travis and Connor sometimes clash over academics"` | `(Travis, clashes_with, academics)` |

**Key capabilities:**

- **Pronoun resolution** — `I/me/my` → user name; `he/she/it/his/her` → the sentence's own primary subject first, then context entity; verb conjugation fixed after substitution
- **Sentence-subject anchoring** — within-sentence pronouns (`his`, `him`, `her`) always resolve to the sentence's own named subject, never to a stale external context or a previously extracted object node
- **Subordinating-conjunction clause splitting** — sentences are split at `even though / although / because / while / which / who` before triple extraction, preventing object bleed across clause boundaries
- **Compound predicate splitting** — `"is small and has 4 legs"` splits at the verb boundary, not at `and`
- **Compound object splitting** — `"has fins and a tail"` produces two separate `has_a` triples
- **Adjective detection** — `"a white pitbull"` extracts `white` as `attribute` and `pitbull` as `is_a` target; 150-word adjective vocabulary
- **Passive voice handling** — `"was adopted in Oklahoma"` is not treated as active-voice teaching
- **Multi-sentence input** — `parse_multi_sentence()` carries a clean single-word proper noun as context across sentences; compound object phrases never become the context entity
- **Reported speech** — `"X thinks/believes/feels Y"` → `(X, believes, Y)`
- **Academic facts** — `"studying X"`, `"interested in X"`, `"passionate about X"` each produce dedicated relation triples
- **Conflict relations** — `"clashes with / disagrees over"` → `clashes_with` predicate
- **Fallback memory** — when a sentence produces zero triples, `parse_multi_sentence()` stores the raw text as a `memory` observation triple so nothing is silently dropped
- **Subjectless sub-clause injection** — sub-clauses that start with a bare verb are prepended with the sentence subject before parsing so they aren't discarded
- **Memory gate** — `can_convert_to_graph()` returns `True` if the statement can be structured; unstructured memory blobs are created only when this returns `False`

---

### `src/inference_engine.py` — Deterministic Inference Engine *(new)*

Derives new facts from existing graph relationships at **query time**. Derived facts are injected into the evidence packet — they are never written to the graph, preventing pollution.

**Rule set:**

| Rule | Description | Example |
|---|---|---|
| **Transitive is_a** | `A→B, B→C ⟹ A→C` | `Travis is_a human, human is_a person ⟹ Travis is_a person` |
| **Attribute inheritance** | `A is_a B, B attribute X ⟹ A attribute X` | `Chance is_a dog, dog attribute four-legged ⟹ Chance attribute four-legged` |
| **has_a inheritance** | `A is_a B, B has_a X ⟹ A has_a X` | `Chance is_a dog, dog has_a tail ⟹ Chance has_a tail` |
| **Synonym propagation** | `A synonym_of B, B is_a C ⟹ A is_a C` | `car synonym_of automobile, automobile is_a vehicle ⟹ car is_a vehicle` |
| **Ownership responsibility** | `A owns B, B requires C ⟹ A responsible_for C` | `Travis owns Chance, Chance requires food ⟹ Travis responsible_for food` |

Derived facts appear in the **Inference tab** of the evidence panel and are included in the context block sent to the prediction engine.

---

### `src/routing.py` — Input Routing Layer

Pre-classifies all user inputs. **Question detection runs before all teaching checks** — this prevents statements like `"who created you?"` from being misrouted as self-teach updates.

Routing priority:

1. `COMMAND` — `/consolidate` etc.
2. `BEHAVIOR_UPDATE` — conduct instructions (`always`, `never`, `you should`)
3. `PREFERENCE_QUERY` — consent / opinion queries
4. `KNOWLEDGE_OFFER` — invitations to teach
5. **`QUESTION`** — ends with `?` or contains interrogative word *(moved before SELF_TEACH)*
6. `SELF_TEACH` — explicit assistant updates (requires capitalized proper noun as subject, not interrogative)
7. `USER_UPDATE` — user profile updates (`my name is`, `I live in`)
8. `KNOWLEDGE` — NLP parser check first, then legacy regex fallback
9. `GRAPH_QUERY` — everything else

---

### `src/learning_engine.py` — Knowledge Ingestion

Parses teaching statements and updates the knowledge graph.

**Processing path:**

```
Statement
  → NLP Parser (primary)    → list of triples  → graph mutations
  → Legacy regex (fallback)  → single triple    → graph mutations
  → can_convert_to_graph()   → False only       → unstructured memory blob
```

Unstructured memory nodes (`Memory_YYYYMMDD_HHMMSS`) are created **only** when the NLP parser cannot extract any structured triples from the statement.

**Correction protocol:** existing edges of the same relation type are demoted (confidence ×0.2) rather than deleted. Original data is preserved in the node's `history` list.

---

### `src/knowledge_graph.py` — In-Memory Graph

Wraps a **NetworkX DiGraph** with typed node/edge objects and high-level query operations.

**Key operations:**
- `bfs_expand(seed_ids, max_depth, min_confidence)` — BFS in both directions, tracking cumulative confidence
- `infer_properties(node_id)` — follows `is_a`, `instance_of`, `part_of`, `derived_from` chains upward
- `find_contradictions()` — returns all `contradicts` edges
- `find_similar_names(threshold)` — detects potential duplicate nodes

**Edge guard:** `add_edge()` will not let an untyped wikilink `related_to` edge overwrite an existing typed semantic edge.

---

### `src/retrieval_engine.py` — Multi-Strategy Search

Scores every node against a query using three additive strategies:

| Strategy | Weight | Trigger |
|---|---|---|
| **TF-IDF** | Proportional to term frequency | Query tokens appear in node content or tags |
| **Name match** | +1.5 / +2.5 | Query token in node name / node name in query |
| **Tag match** | +1.0 per match | Node tag appears in query |
| **Inter-topic path** | +8.0 per path node | Shortest path between query topics (including `required_entities`) |

The inter-topic shortest-path walk now includes `required_entities` from the query intent so intermediate ownership nodes (e.g. `Chance` on the path `Travis → Chance → dog`) are always seeded into the evidence packet even without an LLM analysis pass.

---

### `src/context_expander.py` — Graph BFS

BFS from seed nodes in both directions. Each hop multiplies confidence (`path_conf = parent_conf × edge_conf`). Hops below `min_expansion_confidence` are pruned.

---

### `src/evidence_builder.py` — Packet Assembly

Combines seed + expanded notes into a single `EvidencePacket`. Deduplicates (seeds take priority), builds the inference chain, and assembles the supporting context text for the prediction engine.

---

### `src/orchestrator.py` — Pipeline Coordinator

Single entry point for all processing. After evidence is built, runs the inference engine and injects derived facts before calling the prediction engine.

```python
trace = orchestrator.process("Is Travis a person?")
# trace.evidence_packet.inference_chain contains:
#   [Inference:transitive_is_a] Travis --is_a--> person
#     (Travis --is_a--> human → human --is_a--> person)
```

---

### `src/prediction_engine.py` — Response Generation

The only component that generates natural language. Receives an `EvidencePacket` (including derived facts) and returns a string. Has no direct graph access.

**Three-block prompt architecture:**

| Block | Contents | Rules |
|---|---|---|
| Core Rules | Hardcoded conduct constraints | Never mixed with other blocks |
| Confidence Mode | `high_confidence` / `partial_confidence` / `low_confidence` | Determined by evidence quality |
| Persona | 6 float traits: directness, curiosity, humor, skepticism, verbosity, warmth | Adjusted by interaction signals |

**Available engines:**

| Engine | API required | Notes |
|---|---|---|
| `TemplatePredictionEngine` | None | Deterministic, offline, instant |
| `OpenRouterPredictionEngine` | OpenRouter key | 200+ models via openrouter.ai |
| `AnthropicPredictionEngine` | Anthropic key | Direct Claude API |

**Ownership query routing** — `_determine_query_target_relations()` detects ownership intent via keywords `own / owns / owned / have / has / belong / belongs` as whole words and prioritizes `owns`, `belongs_to`, and `has_a` edges before falling through to identity (`is_a`) handlers. This ensures queries like `"Does Travis own a dog?"` evaluate the full ownership chain `Travis --owns--> Chance --is_a--> dog` rather than surfacing unrelated identity facts.

---

### `src/consolidation.py` — Periodic Maintenance

Run on demand to analyse the graph.

| Pass | What it does |
|---|---|
| **Duplicate detection** | Flags node pairs with ≥85% name similarity |
| **Contradiction detection** | Returns all `contradicts` edges |
| **Low-confidence flagging** | Lists nodes below confidence cutoff |
| **Abstraction generation** | Auto-creates concept summary when 3+ nodes share a parent |

Nothing is deleted automatically.

---

### `src/self_model.py` — Assistant Identity

Stores the assistant's own identity attributes in `vault/meta/self_model.json`. **Never stored as a KnowledgeNode and never indexed by the retrieval engine.**

**What it manages:**

| Attribute | Example |
|---|---|
| `name` | "Seed" |
| `version` | "1.0" |
| `created_by` | "Travis" |
| `purpose` | "transparent knowledge assistant" |
| `role` | "cognitive operating system" |
| Any custom attribute | set via `"your X is Y"` |

**Query vs. teach routing:** `_SELF_QUERY_RE` detects identity questions (`"who are you?"`, `"what's your name?"`) and routes them to the self-model reader. `_ATTR_PATTERNS` detects identity updates (`"your name is Seed"`) and routes them to the self-model writer.

A `_CAPABILITY_QUERY_RE` guard prevents false positive self-queries — `"do you know what a dog is?"` routes to knowledge retrieval, not the self-model, even though it contains `"you"`.

Attribute updates push old values into a `history` list so no identity data is ever permanently overwritten.

---

### `src/social_model.py` — Social & User Layer

Manages conversation-layer interactions that should never touch the knowledge graph.

**Three components:**

**`UserModel`** — persists who the user is (`vault/meta/user_model.json`). Updated by `INTRODUCTION` social events (`"my name is Travis"`). Never indexed by the retrieval engine.

**`ConversationState`** — in-memory session tracking: turn count, last topic, message history. Resets on server restart.

**`SocialDetector`** — classifies inputs before routing:

| Social type | Example | Handling |
|---|---|---|
| `GREETING` | "hey!", "good morning" | SocialResponder; no graph read |
| `FAREWELL` | "bye", "talk later" | SocialResponder |
| `THANKS` | "thanks", "appreciate it" | SocialResponder |
| `INTRODUCTION` | "my name is Travis" | Updates UserModel |
| `WELLBEING_QUERY` | "how are you?" | SocialResponder |
| `COMPLIMENT` | "great job" | SocialResponder |
| `EMOTIONAL_DISTRESS` | "I'm really struggling" | SocialResponder with empathy path |
| `USER_QUERY` | "what is my name?" | Reads UserModel |

**`SocialResponder`** — generates warm, contextual responses using `SelfModel + UserModel + ConversationState`. Has no access to the knowledge graph — it handles conversation, not facts.

---

### `src/behavior_model.py` — Conduct Rules

Persists user instructions about how the assistant should behave, stored in `vault/meta/behavior_model.json`. Triggered by the `BEHAVIOR_UPDATE` route (inputs containing `always`, `never`, `you should`, `when you`, etc.).

Rules are categorized automatically: `fallback_response`, `politeness`, `verbosity`, `general_conduct`. Injected into the prediction engine's system prompt alongside persona traits.

---

### `src/curiosity_engine.py` — Knowledge Gap Tracking

Tracks concepts the system has encountered but doesn't yet have definitions for. When a new node is created that points to an undefined concept, the curiosity engine registers a **gap** and generates a targeted learning question.

**How it works:**
1. After a teach event, the system scans new nodes for outbound edges to concept nodes with no content
2. Unresolved gaps are stored in `vault/meta/curiosity_properties.json`
3. On the next relevant query, the system appends: `"I don't currently have a definition for 'X.' How would you define it?"`
4. Once the user teaches the concept, the gap is marked `resolved`

This creates a natural feedback loop: the more you teach, the more specifically the system asks.

---

### `src/goal_engine.py` — Internal Learning Objectives

Generates and tracks structured goals that drive the system toward a more complete knowledge graph. Goals are persisted in `vault/meta/goals.json`.

**Goal types:**

| Type | Trigger | Example |
|---|---|---|
| `conflict_resolution` | Two competing edges of the same relation type exist | `Dogs --is_a--> mammal` and `Dogs --is_a--> reptile` |
| `confidence_boosting` | A node's confidence drops below 0.5 | `pitbull` node at 0.3 confidence |
| `property_gap` | An entity node is missing expected properties | `Chance` has no breed or age |
| `concept_abstraction` | 3+ nodes share a parent — abstract concept should be created | `golden, labrador, pitbull` all `is_a dog` |

**Resolution:** `check_resolutions()` runs after every graph write. A goal auto-resolves when its triggering condition is no longer present (conflicting edge demoted below 0.15, property now present, etc.).

---

### `web/server.py` — FastAPI Backend

Bound to `0.0.0.0` so it's accessible on the local network (e.g., mobile devices). Exposes all endpoints listed in the [API Reference](#api-reference).

**Additional endpoints added:**

| Endpoint | Purpose |
|---|---|
| `POST /api/tts` | Edge TTS text-to-speech (returns MP3 audio stream) |
| `GET /api/tts/voices` | List available English Edge TTS voices |
| `GET /api/gamification` | Current points, level, and stats |

Every `POST /api/process` response now includes a `gamification` block with points earned and current level.

---

### `web/static/` — Frontend SPA

Mobile-first single-page application. No build step, no framework.

**Libraries:**
- **Marked.js** — markdown rendering
- **Cytoscape.js** — knowledge graph visualization

---

## Installation

### Requirements
- Python 3.10+
- pip

### Steps

```bash
cd cognitive_architecture
pip install -r requirements.txt
```

**`requirements.txt`**
```
networkx>=3.2
python-frontmatter>=1.1
anthropic>=0.30
openai>=1.30
rich>=13.7
scikit-learn>=1.4
numpy>=1.26
fastapi>=0.110
uvicorn[standard]>=0.27
python-multipart>=0.0.9
edge-tts>=6.1.9
```

### Optional: API Keys

```bash
# OpenRouter (recommended — 200+ models, free tier available)
set OPENROUTER_API_KEY=sk-or-v1-...

# Anthropic direct
set ANTHROPIC_API_KEY=sk-ant-...
```

Keys can also be entered in the web UI at runtime.

---

## Running the System

### Web UI (recommended)

```bash
python start_web.py
```

```
  Cognitive Architecture  —  Web UI
  Local:    http://localhost:7860
  Network:  http://192.168.1.x:7860
```

Any device on the same network can open the Network URL — mobile-friendly layout activates automatically below 768px.

Options:
```bash
python start_web.py --port 8080       # custom port
python start_web.py --host 127.0.0.1  # localhost only
```

### Terminal CLI

```bash
python main.py
```

| Command | Effect |
|---|---|
| `:debug` | Toggle debug mode |
| `:stats` | Print graph statistics |
| `:consolidate` | Run consolidation pass |
| `:reload` | Reload vault from disk |
| `:inspect <name>` | Inspect a node |
| `:export` | Save last evidence packet to JSON |
| `:engine claude` | Switch to Anthropic engine |
| `:engine template` | Switch to Template engine |

---

## Web UI Guide

### Header Bar

```
[⬤ Cognitive OS]  [▲ 12 nodes] [↔ 8 edges] [Template ▼]  [⚪ 0 pts  Novice]
[↺] [⊟] [⊞] [⬡] [✖]
```

| Element | Action |
|---|---|
| **Engine badge** | Click to open engine picker |
| **Points / Level chip** | Click to open gamification progress panel |
| **↺ Reload** | Re-reads vault from disk |
| **⊟ Nodes** | Opens node browser |
| **⊞ Consolidate** | Runs consolidation pass |
| **⬡ Graph** | Opens Cytoscape graph modal |
| **✖ Reset** | Archives all notes to `vault/meta/trash/` and wipes graph |

### Mobile Bottom Nav

On screens narrower than 768px, a bottom navigation bar replaces the side-by-side layout:

| Tab | Shows |
|---|---|
| **💬 Chat** | Conversation |
| **🔍 Evidence** | Evidence / Traversal / Inference tabs |
| **🗂 Nodes** | Node browser |

### Input Bar

- **Text input** — type query or teaching statement, press Enter or tap Send
- **🎙 Mic button** — voice input via Web Speech API; auto-sends when you stop talking (mobile-optimized)
- **🔊 / 🔇 button** — toggle Edge TTS voice response (persists across sessions)
- **Send button** — submit

### Chat Panel

Each response shows:
- Full response (markdown rendered)
- Source chip: `⊞ N nodes · M steps` — click to focus evidence panel
- Points earned: `+10 pts` (green, when points were awarded)
- Processing time in milliseconds
- Timestamp

### Evidence Panel

#### Evidence Tab
- **Extracted Concepts** — tokens pulled from the query
- **Seed Nodes** — directly matched nodes (green chips)
- **Retrieved Notes** — expandable cards per node (type, score, confidence, retrieval method, hop distance, preview)
- **Confidence Scores** — bar chart ranking by combined confidence

#### Traversal Tab
Visual chain of every graph edge followed during BFS:
```
[Chance] --is_a--> [pitbull]    90%
[Chance] --attribute--> [white] 90%
```

#### Inference Tab
All inference chain entries, including derived facts from the inference engine:
```
[Direct retrieval] 'Travis' via name_match
[Inference:transitive_is_a] Travis --is_a--> person
  (Travis --is_a--> human → human --is_a--> person)
[Inference:attribute_inheritance] Chance --attribute--> friendly
  (Chance --is_a--> pitbull → pitbull --attribute--> friendly)
```

| Colour | Prefix | Source |
|---|---|---|
| Green | `[Direct retrieval]` | Retrieval engine |
| Yellow | `[Inheritance]` | Graph `infer_properties()` |
| Cyan | Traversal steps | BFS expansion |
| Purple | `[Inference:rule_name]` | Deterministic inference engine |

#### Nodes Tab
Searchable list of all graph nodes. Click any node for full inspector (metadata, content, all edges, inferred properties, history).

### Graph Modal

Full Cytoscape.js visualization. Node size and edge width scale with confidence. Click a node to inspect it.

| Colour | Type |
|---|---|
| Blue | Entity |
| Purple | Concept |
| Green | Memory |
| Orange | Rule |
| Cyan | Behavior |

---

## The Knowledge Graph

### Node Types

| Type | Used for | Example |
|---|---|---|
| `entity` | Named individuals and specific objects | `Chance`, `Travis`, `Alabama` |
| `concept` | Abstract categories and properties | `dog`, `mammal`, `sweet` |
| `memory` | Unstructured observations (last resort) | `Memory_20260605_...` |
| `rule` | Hardcoded system rules | loaded from vault |
| `behavior` | Conduct guidance | loaded from vault |

### Relation Types

| Relation | Meaning |
|---|---|
| `is_a` | Taxonomy / category membership |
| `has_a` | Composition / possession |
| `attribute` | Descriptive property |
| `owns` | Ownership |
| `belongs_to` | Inverse ownership |
| `lives_in` / `located_in` | Location |
| `origin` / `origin_location` | Source / birthplace |
| `adopted_from` | Adoption provenance |
| `likes` / `knows` | Social relations |
| `believes` | Reported speech / mental state (`X thinks Y`) |
| `studies` | Academic subject enrollment |
| `interested_in` | Interest or passion |
| `clashes_with` | Conflict or disagreement |
| `pushes` | Social pressure |
| `spends_time` | Activity pattern |
| `memory` | Raw text fallback when no structured triple is extractable |
| `synonym_of` | Equivalence |
| `causes` / `contradicts` | Causal / contradiction |
| `part_of` / `derived_from` | Containment / derivation |

### Confidence Scores

Every node and edge has a `confidence` float (0–1).

| Initial confidence | Situation |
|---|---|
| 1.0 | Seed vault facts |
| 0.9 | User-taught facts |
| 0.85 | Unstructured memory |
| 0.7 | Personal observations |
| Reinforced | Same fact taught again: `old + (1 - old) × 0.1` |
| Demoted | Corrected: `old × 0.2` |

---

## Teaching the System

The system auto-detects teaching statements vs. queries. No explicit prefix required, but prefixes are supported:

```
Remember that Chance is a white pitbull.
Learn: dogs are mammals.
Note that Travis lives in Alabama.
```

### What the parser now handles correctly

**Compound attributes and possessions:**
```
User: a cat is small and has 4 legs and a tail
Graph: cat --attribute--> small
       cat --has_a--> 4 legs
       cat --has_a--> tail
```

**Adjective+noun decomposition:**
```
User: Chance is a white pitbull
Graph: Chance --is_a--> pitbull
       Chance --attribute--> white
```

**Origin/source:**
```
User: humans come from earth
Graph: humans --origin--> earth
```

**Pronoun resolution — sentence-anchored:**
```
User: I live in Alabama
Graph: Travis --lives_in--> Alabama   (when user name is Travis)

User: Chance is a dog. He is sweet.
Graph: Chance --is_a--> dog
       Chance --attribute--> sweet    (he → Chance; context carried across sentence boundary)

User: Connor spends his free time working on beats.
Graph: Connor --spends_time--> working on beats
      (his → Connor — sentence's own subject, not a stale external entity)
```

**Compound adoption statement:**
```
User: I got him from the pound in Oklahoma
      (with Chance as active context entity)
Graph: Travis --owns--> Chance
       Chance --adopted_from--> animal shelter
       Chance --origin_location--> Oklahoma
```

**Reported speech / mental states:**
```
User: Travis thinks Connor has a lot of potential
Graph: Travis --believes--> Connor has a lot of potential
```

**Academic and interest facts:**
```
User: Connor is studying computer science
Graph: Connor --studies--> computer science

User: Connor is interested in game development and audio programming
Graph: Connor --interested_in--> game development
       Connor --interested_in--> audio programming
```

**Conflict and tension:**
```
User: Travis and Connor sometimes clash over academics
Graph: Travis --clashes_with--> academics
```

**Compound subordinating-conjunction sentences (no clause bleed):**
```
User: Travis thinks Connor has a lot of potential even though they sometimes clash
Graph: Travis --believes--> Connor has a lot of potential
       (second clause parsed independently; "lot of potential" never becomes a subject)
```

**Multi-claim sentences:**
```
User: Chance is a white pitbull. I got him from the pound in Oklahoma. Travis owns Chance.
Graph: Chance --is_a--> pitbull
       Chance --attribute--> white
       Travis --owns--> Chance
       Chance --adopted_from--> animal shelter
       Chance --origin_location--> Oklahoma
```

### Corrections

Prefix with `Actually,` or `Correction:`:
```
User: Actually, Chance is a Labrador
```
Old edge confidence is demoted to 20%. New edge added at 95% confidence. Original data preserved in history.

---

## The NLP Parser

`src/nlp_parser.py` is the translation layer between natural language and graph structure.

### Processing pipeline — single sentence

```
Raw text
  → resolve pronouns (I/me/my/he/she/it/his/her)
  → strip teaching prefixes (remember that, learn:, etc.)
  → find first main verb → extract subject
  → split compound predicates at verb boundaries
  → parse each predicate clause into a Triple
  → filter invalid subjects
  → return list[Triple]
```

### Processing pipeline — multi-sentence (`parse_multi_sentence`)

```
Paragraph
  → split on sentence boundaries (.!?;)
  → for each sentence:
      → detect sentence's own primary subject (first named word)
      → pass it as first active_entity for within-sentence pronoun resolution
      → split on subordinating conjunctions (even though / because / while / which …)
      → for each sub-clause:
          → if subjectless (starts with bare verb), prepend sentence subject
          → parse_statement() with clause_context = sentence subject
      → if zero triples produced: emit fallback (subject, memory, raw_text)
  → update carried context: only single-word proper nouns promoted
  → return all_triples
```

### Pronoun resolution rules

| Pronoun | Resolves to |
|---|---|
| `I / me / my / we / our` | `user_name` |
| `he / she / it / him / her / his / its / they / them / their` | Sentence's own primary subject first; falls back to `context_entity` when sentence starts with a pronoun |
| Cross-sentence carry | `context_entity` is only promoted to the next sentence if it is a clean single-word proper noun — compound phrases like `"black spots"` or `"lot of potential"` are never promoted |

### Adjective detection

A word is treated as a descriptor (→ `attribute` relation) rather than a noun (→ `is_a` relation) when:
- It appears in the 150-word adjective vocabulary, OR
- It matches a common adjectival suffix: `-ful`, `-less`, `-ous`, `-ive`, `-ish`, `-able`, `-ible`

### Verb categories

| Category | Trigger words | Predicate emitted |
|---|---|---|
| `owns` | owns, own | `owns` |
| `has` | has, have | `has_a` or `owns` (for pet/vehicle nouns) |
| `is` | is, are, was, were, am | `is_a`, `attribute`, `color`, `marking` |
| `lives_in` | lives in, resides in, based in | `lives_in` / `located_in` |
| `believes` | thinks, believes, feels, says, claims | `believes` |
| `studies` | studies, studying, majors in | `studies` |
| `interested_in` | interested in, passionate about | `interested_in` |
| `clashes_with` | clashes with, disagrees with/over | `clashes_with` |
| `pushes` | pushes | `pushes` |
| `spends_time` | spends (adj?) time | `spends_time` |
| `likes` | likes, loves, enjoys | `likes` |
| `origin` | comes from, is from | `origin` |
| `adopted_*` | was adopted in/from | `adopted_from`, `origin_location` |
| `works_at` | works in/at/for | `works_at` |
| `uses` | uses, used | `uses` |
| `makes` | makes, creates, builds | `creates` |

### Memory gate

Before creating an unstructured memory blob, `can_convert_to_graph()` is called. If it returns `True`, the statement produces structured triples and does not need a memory node. If it returns `False`, an unstructured memory blob is created. Additionally, `parse_multi_sentence()` now emits a `(subject, memory, raw_text)` fallback triple for any sentence that produces zero structured triples, ensuring nothing is silently dropped.

---

## The Inference Engine

`src/inference_engine.py` runs at query time over the set of retrieved nodes.

### How it works

1. For each retrieved node, walk outbound `is_a` edges upward
2. At each parent, collect `attribute` and `has_a` edges and project them onto the original node
3. Continue recursively up to depth 5
4. De-duplicate derived facts
5. Inject into evidence packet (context block + inference chain)

### What this enables

```
# You taught:
Chance is a dog
dogs are mammals
mammals are animals

# Query: Is Chance an animal?
# Inference engine derives:
Chance --is_a--> mammal  (via Chance→dog→mammal)
Chance --is_a--> animal  (via Chance→dog→mammal→animal)
```

> **Note on plural normalization:** `"dogs are mammals"` creates a `dogs` node while `"Chance is a dog"` links to `dog`. These are currently stored as separate nodes. Teach consistently (`"a dog is a mammal"`) or use consolidation to merge near-duplicates.

---

## The Evidence Packet

```python
@dataclass
class EvidencePacket:
    query: str
    query_concepts: list[str]        # tokens extracted from the query
    seed_nodes: list[str]            # directly retrieved node names
    retrieved_notes: list[RetrievedNote]  # all nodes with scores + reasons
    traversal_steps: list[TraversalStep]  # every BFS hop taken
    inference_chain: list[str]       # human-readable audit trail
    confidence_scores: dict[str, float]
    supporting_context: str          # full text block sent to prediction engine
    confidence_mode: str             # high / partial / low
    evidence_confidence: float
```

The `supporting_context` now includes a `=== DERIVED INFERENCES ===` section when the inference engine produces results.

---

## Prediction Engines

### Three-block prompt system

Blocks are constructed independently and never mixed:

**Block 1 — Core Rules** (hardcoded)
```
You are a transparent knowledge assistant.
Never invent facts not in the evidence packet.
Personality traits affect communication style, not truthfulness.
```

**Block 2 — Confidence Mode** (derived from evidence quality)
```
high_confidence:    State facts clearly, cite nodes by name.
partial_confidence: Clearly separate what you know from what you don't.
low_confidence:     Never guess. Explain exactly what's missing.
```

**Block 3 — Persona** (from persona.json)
```
6 traits (0.05–0.95): directness, curiosity, humor, skepticism, verbosity, warmth
Adjusted in real-time by interaction signals.
```

### Switching engines at runtime

Via web UI: click the engine badge in the header.

Via API:
```bash
# Template (no API key)
curl -X POST /api/engine -d '{"engine":"template"}'

# OpenRouter
curl -X POST /api/engine -d '{"engine":"openrouter","model":"meta-llama/llama-3.3-70b-instruct:free","api_key":"sk-or-v1-..."}'

# Claude
curl -X POST /api/engine -d '{"engine":"claude","api_key":"sk-ant-..."}'
```

---

## Curiosity & Goal Engine

These two systems form the **proactive intelligence layer** — the part of the architecture that drives the system to actively fill gaps rather than passively waiting for input.

### Curiosity Engine (`src/curiosity_engine.py`)

Tracks concepts the system has been told about but hasn't yet been given definitions for. When a teach event creates an edge pointing to a node with no content (e.g. `Chance --is_a--> pitbull` but `pitbull` has no body text), the curiosity engine registers a knowledge gap.

On the next relevant exchange, the system will ask:
```
I don't currently have a definition for "pitbull."
How would you define it?
```

Gaps are stored in `vault/meta/curiosity_properties.json`. Once the concept is taught, the gap is marked `resolved`. This creates a natural back-and-forth where the system progressively deepens its understanding through targeted questions rather than accepting incomplete knowledge silently.

### Goal Engine (`src/goal_engine.py`)

Generates and manages internal **learning objectives** based on the current state of the graph. Goals are persisted in `vault/meta/goals.json` and checked after every write operation.

| Goal type | What triggers it | Resolved when |
|---|---|---|
| `conflict_resolution` | Two competing edges of the same relation on one node | Competing edge demoted below 0.15 confidence |
| `confidence_boosting` | A node's confidence falls below 0.5 | Node confidence rises above 0.5 |
| `property_gap` | An entity node (pet, person) is missing expected fields like breed or age | Property edge is added |
| `concept_abstraction` | 3+ specific nodes all share the same parent | A summary concept node is created |

Goals are surfaced in responses as prompts for clarification — the system doesn't invent facts to resolve them, it asks.

---

## Social & Persona Systems

### Persona (`src/persona.py`)

Six continuous float traits (0.05–0.95) define the assistant's communication style:

| Trait | Low | High |
|---|---|---|
| `directness` | Hedging, exploratory | Blunt, confident |
| `curiosity` | Accepts answers at face value | Always asks follow-ups |
| `humor` | Serious, professional | Playful, self-aware |
| `skepticism` | Trusts readily | Questions everything |
| `verbosity` | Terse, minimal | Detailed, elaborate |
| `warmth` | Neutral, clinical | Empathetic, personable |

Traits are stored in `vault/meta/persona.json` and adjust in real-time based on interaction signals (e.g. `user_requested_shorter` reduces verbosity). The current persona is injected into the prediction engine's system prompt as a behavioral modifier — it affects *how* the system communicates, never *what facts* it states.

### Social Detection (`src/social_model.py`)

Classifies inputs as social interactions before they reach the routing layer. Social inputs bypass the knowledge graph entirely and are handled by the `SocialResponder` using only `SelfModel + UserModel + ConversationState`.

Emotional distress detection is handled with a separate empathy path — the system will not route distress signals through the fact-retrieval pipeline.

### Behavior Model (`src/behavior_model.py`)

Stores user conduct instructions (`"always include a summary when you say hello"`, `"be brief"`). Triggered by the `BEHAVIOR_UPDATE` route. Persisted in `vault/meta/behavior_model.json` and injected into the prediction engine alongside persona.

---

## Gamification

The system tracks learning progress in `vault/meta/gamification.json`.

### Points

| Action | Points |
|---|---|
| Teach a new concept node | +10 per node |
| Add a new relationship | +5 per edge |
| Correct an existing fact | +15 |
| Ask a question | +2 |
| Deep graph traversal | +1 per hop (max 5) |

### Levels

| Points | Level |
|---|---|
| 0 | ⚪ Novice |
| 50 | 🔵 Apprentice |
| 150 | 🟣 Scholar |
| 400 | 🟡 Sage |
| 900 | 🔴 Oracle |
| 2000 | ⭐ Architect |

Click the points chip in the header to open the full progress panel.

### Voice Responses (Edge TTS)

The 🔊 button in the input bar toggles spoken responses via Microsoft Edge TTS. State persists in `localStorage`. The backend `/api/tts` endpoint strips markdown before speaking. Voice: `en-US-AriaNeural` (default).

---

## Vault File Format

Every knowledge node is a standard Obsidian markdown file:

```markdown
---
id: "550e8400-e29b-41d4-a716-446655440000"
name: "Chance"
type: "entity"
confidence: 0.9
tags: []
source: "user_input"
created_at: "2026-06-05T05:19:42"
modified_at: "2026-06-05T05:19:42"
relationships:
  - target: "[[pitbull]]"
    relation: "is_a"
    confidence: 0.9
  - target: "[[white]]"
    relation: "attribute"
    confidence: 0.9
  - target: "[[sweet]]"
    relation: "attribute"
    confidence: 0.9
  - target: "[[four legs]]"
    relation: "has_a"
    confidence: 0.9
  - target: "[[animal shelter]]"
    relation: "adopted_from"
    confidence: 0.9
  - target: "[[Oklahoma]]"
    relation: "origin_location"
    confidence: 0.9
history:
  - timestamp: "2026-06-05T05:19:42"
    action: "created"
    source: "user_input"
---

# Chance

```

All files are readable in Obsidian with full wikilink navigation.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/process` | Submit a query or teaching statement |
| `GET` | `/api/stats` | Graph statistics + current engine |
| `GET` | `/api/gamification` | Current points, level, stats |
| `POST` | `/api/tts` | Text-to-speech (body: `{text, voice}`) |
| `GET` | `/api/tts/voices` | List English TTS voices |
| `GET` | `/api/graph` | Full graph data for Cytoscape |
| `GET` | `/api/nodes` | All nodes (name, type, confidence, tags) |
| `GET` | `/api/node/{name}` | Full node detail with edges + inferences |
| `POST` | `/api/consolidate` | Run consolidation pass |
| `POST` | `/api/reload` | Reload vault from disk |
| `POST` | `/api/reset` | Archive all notes + wipe graph |
| `POST` | `/api/engine` | Switch prediction engine |
| `GET` | `/api/models` | OpenRouter model list |
| `POST` | `/api/verify-key` | Verify an OpenRouter API key |
| `POST` | `/api/setenv` | Set `ANTHROPIC_API_KEY` or `OPENROUTER_API_KEY` |
| `GET` | `/api/user` | User model snapshot |
| `GET` | `/api/self` | Assistant self-model snapshot |
| `GET` | `/api/persona` | Persona trait snapshot |
| `POST` | `/api/persona` | Update a persona trait |

### `POST /api/process`

**Request:**
```json
{ "text": "Chance is a white pitbull" }
```

**Response:**
```json
{
  "query": "Chance is a white pitbull",
  "response": "Knowledge graph updated.\n  + Edge: Chance --is_a--> pitbull\n  + Edge: Chance --attribute--> white",
  "processing_time_ms": 12.4,
  "engine_name": "LearningEngine",
  "is_learning": true,
  "learning_result": {
    "parsed": true,
    "subject": "Chance",
    "relation": "is_a",
    "object": "pitbull",
    "nodes_created": ["Chance", "pitbull", "white"],
    "edges_created": ["Chance --is_a--> pitbull", "Chance --attribute--> white"]
  },
  "gamification": {
    "points": 45,
    "earned": 35,
    "level": "Novice",
    "level_icon": "⚪",
    "next_threshold": 50,
    "concepts_taught": 3,
    "queries_made": 2,
    "corrections_made": 0
  },
  "evidence": { ... }
}
```

---

## Project Structure

```
cognitive_architecture/
├── src/
│   ├── nlp_parser.py        ← NLP → triple translation layer (NEW)
│   ├── inference_engine.py  ← deterministic inference rules (NEW)
│   ├── orchestrator.py      ← pipeline coordinator
│   ├── routing.py           ← input classification (question-first ordering)
│   ├── learning_engine.py   ← graph ingestion (uses nlp_parser)
│   ├── knowledge_graph.py   ← NetworkX DiGraph wrapper
│   ├── retrieval_engine.py  ← TF-IDF + name + tag search
│   ├── context_expander.py  ← BFS graph expansion
│   ├── evidence_builder.py  ← evidence packet assembly
│   ├── prediction_engine.py ← Template / OpenRouter / Anthropic
│   ├── consolidation.py     ← dedup / contradiction / abstraction
│   ├── vault_manager.py     ← Obsidian markdown I/O
│   ├── models.py            ← data classes
│   ├── persona.py           ← communication style traits
│   ├── self_model.py        ← assistant identity
│   ├── social_model.py      ← user model + social detection
│   ├── behavior_model.py    ← conduct rules
│   ├── preference_model.py  ← assistant preferences
│   └── curiosity_engine.py  ← gap tracking
├── web/
│   ├── server.py            ← FastAPI backend (TTS + gamification endpoints)
│   └── static/
│       ├── index.html       ← SPA (mobile-first, bottom nav)
│       ├── style.css        ← mobile-responsive dark theme
│       └── app.js           ← voice I/O, TTS, gamification HUD
├── vault/
│   ├── entities/            ← named individual nodes
│   ├── concepts/            ← abstract category nodes
│   ├── memories/            ← unstructured memory nodes
│   ├── rules/               ← rule nodes
│   ├── behaviors/           ← behavior nodes
│   └── meta/
│       ├── self_model.json
│       ├── persona.json
│       ├── user_model.json
│       ├── behavior_model.json
│       ├── gamification.json
│       └── trash/           ← archived notes (recoverable)
├── main.py                  ← terminal CLI entry point
├── start_web.py             ← web server entry point
└── requirements.txt
```

---

## Troubleshooting

### "who created you?" is updating my identity instead of answering

Fixed in current version. Questions (ending with `?` or containing interrogative words) are now routed before self-teach detection. Restart the server to pick up the fix.

### Compound sentences only create one edge

The old regex-based parser matched a single pattern against the whole sentence. The new NLP parser in `src/nlp_parser.py` splits compound predicates and objects before insertion. If you see single-edge behavior, the server may be running old code — restart it.

### A compound sentence's tail is attaching to the wrong subject (e.g. "lot of potential has solid relationship")

This was caused by clause-level subject bleeding — the object of the first clause was promoted to subject of the second clause across a conjunction boundary. Fixed: `parse_multi_sentence()` now splits on subordinating conjunctions (`even though`, `although`, `because`, `while`, `which`, etc.) before triple extraction, and each sub-clause is parsed with the original sentence's primary subject as its context anchor.

### Within-sentence pronouns resolving to a stale external entity (e.g. "Connor is in Travis's free time")

This was caused by `his/her/him` resolving to `context_entity` (carried from a previous sentence) rather than to the sentence's own subject. Fixed: `parse_multi_sentence()` now passes the sentence's first named word as the first `active_entity`, anchoring within-sentence pronoun resolution to the sentence's own subject.

### Facts about complex relationships are being dropped (college year, interests, tensions)

Sentences involving `studies`, `interested in`, `thinks/believes`, `clashes with` were not matched by any verb pattern and silently returned no triples. Fixed: these verb categories are now registered in `_VERB_PATTERNS` with dedicated handlers in `_parse_predicate_clause`. Additionally, any sentence that still produces zero triples is stored as a raw `memory` observation rather than discarded.

### "dogs are mammals" and "Chance is a dog" don't chain in inference

The system stores `dogs` (plural) and `dog` (singular) as different nodes. Teach consistently:
```
a dog is a mammal       ← creates: dog --is_a--> mammal
Chance is a dog         ← creates: Chance --is_a--> dog
```
Or use **Consolidate** to merge near-duplicate nodes after teaching.

### Voice (TTS) is not working

- Requires an internet connection (Edge TTS calls Microsoft's service)
- Check that `edge-tts>=6.1.9` is installed: `pip install edge-tts`
- The 🔊 button must be active (not 🔇)

### Graph is not updating after teaching

Click **↺ Reload** in the header bar to re-read the vault from disk into the in-memory graph. This is rarely needed — the graph updates in-memory immediately on teach — but useful after manual vault edits.

### Evidence panel shows no inference chain

Inference only runs on query routes (`QUESTION`, `GRAPH_QUERY`). Teaching statements route directly to the learning engine and produce no evidence packet. Ask a question about the concept you just taught to see inference.
