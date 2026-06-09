# The Reasoning Pipeline: From Query to Response
### How the System Retrieves, Derives, and Synthesizes Knowledge

---

## Overview

When you ask `"Does Travis own a dog?"`, the system does not pass your question to a language model and hope for a good answer. It executes a deterministic six-stage pipeline that retrieves relevant graph nodes, walks their relationships, derives new facts by inference, assembles a fully traceable evidence packet, and only then calls the prediction engine — which has no direct graph access.

Every response is traceable back to specific vault nodes. If the system says "yes", you can inspect exactly which nodes and edges led to that conclusion.

---

## Stage 1: Routing & Query Classification

`src/routing.py` classifies the input before any retrieval occurs.

A query reaches the reasoning pipeline via one of two routes:

- **`QUESTION`** — detected first, before all teaching routes. Triggered by `?`, interrogative words (`who`, `what`, `where`, `when`, `why`, `how`), or auxiliary verbs at the start (`does`, `do`, `is`, `are`, `can`, `could`, `will`, `would`, `should`).
- **`GRAPH_QUERY`** — a statement that is clearly a request for information but doesn't match question patterns.

The question safety gate ensures that `"Does Travis own a dog?"` is never misrouted to the learning pipeline.

---

## Stage 2: Query Understanding

`src/query_understanding.py` parses the query to extract:

- **Concepts** — key tokens extracted from the query (e.g., `["Travis", "dog"]`)
- **Intent** — the type of question being asked (ownership, identity, attribute, location, etc.)
- **Required entities** — named nodes that must appear in the evidence packet
- **Target relations** — which edge types are most relevant to the intent

**Ownership intent detection** is handled specially. Keywords `own`, `owns`, `owned`, `have`, `has`, `belong`, `belongs` (as whole words) flag an ownership query. The system then prioritizes `owns`, `belongs_to`, and `has_a` edges during retrieval before falling through to identity edges. This ensures `"Does Travis own a dog?"` evaluates the full ownership chain `Travis --owns--> Chance --is_a--> dog` rather than surfacing unrelated `is_a` facts about Travis.

---

## Stage 3: Retrieval

`src/retrieval_engine.py` scores every node in the graph against the query using four additive strategies:

| Strategy | Score contribution | Trigger condition |
|---|---|---|
| **TF-IDF** | Proportional to term frequency | Query tokens appear in node content or tags |
| **Name match** | +1.5 | Query token appears in node name |
| **Name match (strong)** | +2.5 | Node name appears in full query string |
| **Tag match** | +1.0 per tag | A node tag appears in the query |
| **Inter-topic shortest path** | +8.0 per path node | Query mentions multiple disconnected topics |

**Inter-topic shortest path** is the most powerful strategy. When a query involves two separate concepts (`Travis` and `dog`), the retrieval engine walks the graph to find the shortest connecting path and scores every node along that path. This ensures intermediate nodes — like `Chance`, which connects `Travis` to `dog` via `Travis --owns--> Chance --is_a--> dog` — are always retrieved even if `Chance` doesn't appear in the query text.

`required_entities` from the query understanding step are also seeded into the retrieval set, preventing critical bridging nodes from being filtered by low TF-IDF scores.

The top-N nodes by combined score become the **seed set**.

---

## Stage 4: Context Expansion (BFS)

`src/context_expander.py` runs a **breadth-first search** outward from the seed set in both directions (following both outbound and inbound edges).

Each hop multiplies the node's confidence by the edge's confidence, creating a **path confidence** that decays with distance:

```
Seed node:    Chance                    (confidence: 0.9)
Hop 1:        pitbull, white, sweet     (0.9 × 0.9 = 0.81)
Hop 2:        dog (via pitbull is_a)    (0.81 × 0.9 = 0.73)
Hop 3:        mammal (via dog is_a)     (0.73 × 0.9 = 0.66)
```

Hops below `min_expansion_confidence` (default: 0.1) are pruned, preventing the BFS from walking into irrelevant distant nodes.

Default expansion depth: **3 hops** — enough for most multi-step inferences (`Connor → 19_year_old → attributes`).

The expanded set is deduplicated (seeds take priority) and passed to the inference engine.

---

## Stage 5: Deterministic Inference

`src/inference_engine.py` runs logical rules at query time over the retrieved + expanded node set. Derived facts are **never written to the graph** — they exist only for this query's evidence packet, preventing graph pollution.

### Inference rules

**1. Transitive is_a**
```
A --is_a--> B  ∧  B --is_a--> C  ⟹  A --is_a--> C
```
*Example: `Travis --is_a--> human`, `human --is_a--> person` ⟹ `Travis --is_a--> person`*

**2. Attribute inheritance**
```
A --is_a--> B  ∧  B --attribute--> X  ⟹  A --attribute--> X
```
*Example: `Chance --is_a--> pitbull`, `pitbull --attribute--> loyal` ⟹ `Chance --attribute--> loyal`*

**3. has_a inheritance**
```
A --is_a--> B  ∧  B --has_a--> X  ⟹  A --has_a--> X
```
*Example: `Chance --is_a--> dog`, `dog --has_a--> tail` ⟹ `Chance --has_a--> tail`*

**4. Synonym propagation**
```
A --synonym_of--> B  ∧  B --is_a--> C  ⟹  A --is_a--> C
```
*Example: `car --synonym_of--> automobile`, `automobile --is_a--> vehicle` ⟹ `car --is_a--> vehicle`*

**5. Ownership responsibility**
```
A --owns--> B  ∧  B --requires--> C  ⟹  A --responsible_for--> C
```
*Example: `Travis --owns--> Chance`, `Chance --requires--> food` ⟹ `Travis --responsible_for--> food`*

**6. Transitive ownership category**
```
A --owns--> B  ∧  B --is_a--> C  ⟹  A --owns--> C (category)
```
*Example: `Travis --owns--> Chance`, `Chance --is_a--> dog` ⟹ `Travis --owns--> dog`*

**7. Category expectation**
```
A --is_a--> B  ∧  B --attribute--> C  ⟹  A --likely_experiences--> C
```
*Example: `Connor --is_a--> 19_year_old`, `19_year_old --attribute--> self-discovery` ⟹ `Connor --likely_experiences--> self-discovery`*

### Confidence propagation

Derived fact confidence is the product of all edge confidences along the inference path:

```
Connor --is_a--> 19_year_old     (0.90)
19_year_old --attribute--> self-discovery  (0.90)
─────────────────────────────────────────────────
Connor --likely_experiences--> self-discovery  (0.90 × 0.90 = 0.81)
```

Inference depth is capped at 5 hops to prevent runaway transitive walks.

---

## Stage 6: Evidence Packet Assembly

`src/evidence_builder.py` compiles all retrieved and derived information into an `EvidencePacket`:

```python
@dataclass
class EvidencePacket:
    query: str
    query_concepts: list[str]          # tokens from the query
    seed_nodes: list[str]              # directly retrieved node names
    retrieved_notes: list[RetrievedNote]  # all nodes with scores + reasons
    traversal_steps: list[TraversalStep]  # every BFS hop taken
    inference_chain: list[str]         # human-readable audit trail
    confidence_scores: dict[str, float]
    supporting_context: str            # full text block sent to prediction engine
    confidence_mode: str               # high / partial / low
    evidence_confidence: float
```

**Confidence mode** is derived from evidence quality:
- `high_confidence` — multiple directly retrieved nodes with strong scores
- `partial_confidence` — some relevant nodes found but coverage is incomplete
- `low_confidence` — little or nothing relevant found

The `supporting_context` field contains everything the prediction engine will see: node summaries, edge descriptions, and a `=== DERIVED INFERENCES ===` section when the inference engine produced results.

---

## Stage 7: Prediction Engine

`src/prediction_engine.py` receives the evidence packet and generates a response. It has **no direct graph access** — it can only see what the evidence packet contains.

### Three-block prompt system

The prompt is constructed in three independent blocks:

**Block 1 — Core Rules (hardcoded)**
```
You are a transparent knowledge assistant.
Never invent facts not in the evidence packet.
Personality traits affect communication style, not truthfulness.
```

**Block 2 — Confidence Mode (derived from evidence quality)**
```
high_confidence:    State facts clearly, cite nodes by name.
partial_confidence: Clearly separate what you know from what you don't.
low_confidence:     Never guess. Explain exactly what's missing.
```

**Block 3 — Persona (from persona.json)**
```
6 float traits (0.05–0.95): directness, curiosity, humor, skepticism, verbosity, warmth
```

### Query-specific synthesis

The prediction engine applies intent-based filtering before generating prose:

- **Ownership queries** — evaluates the full ownership chain (`Travis → Chance → dog`) and returns a direct boolean answer plus the chain
- **Identity queries** — filters for `is_a` and `attribute` edges about the target
- **Attribute/property queries** — filters for `attribute`, `has_a`, `likely_experiences` edges
- **Inference queries** — pulls from the `inference_chain` for derived facts

### Response format

```markdown
Yes. Travis owns Chance, who is a pitbull (dog).

### Reasoning Path
• Travis --owns--> Chance
• Chance --is_a--> pitbull
• pitbull --is_a--> dog
Conclusion: Travis owns a dog. Confidence: 81%
```

### Prediction engine options

| Engine | API key required | Notes |
|---|---|---|
| `TemplatePredictionEngine` | None | Deterministic, offline, instant (~4.5 ms) |
| `OpenRouterPredictionEngine` | OpenRouter key | 200+ models via openrouter.ai |
| `AnthropicPredictionEngine` | Anthropic key | Direct Claude API (~1200 ms) |

The LLM is the last step in the pipeline and the only component that produces natural language. All knowledge, reasoning, and confidence derivation happens before it is called.

---

## Caching

`src/orchestrator.py` maintains two cache tables for read queries:

- **Intent Cache** — caches the parsed query intent and target classifications
- **Response Cache** — caches complete `ProcessingTrace` objects for identical queries

**Invalidation:** Both caches are completely cleared on any write operation (new node, edge, correction, reload). This ensures strict consistency — a cached response is never served after the graph changes.

**Latency impact:**
- Cold query (Template engine): ~4.5 ms
- Cold query (Anthropic engine): ~1200 ms
- Warm cache hit: < 0.1 ms

---

## Full Trace Example

**Query:** `"Is Travis a person?"`

**Stage 1 — Routing:** `QUESTION` (contains `is` + entity name + `?`)

**Stage 2 — Query understanding:**
- Concepts: `["Travis", "person"]`
- Intent: identity (`is_a`)

**Stage 3 — Retrieval:**
- Direct match: `Travis` node (name match +2.5)
- `person` concept not in graph; no direct match

**Stage 4 — BFS expansion from Travis:**
- Hop 1: `Travis --is_a--> human` (0.81)
- Hop 1: `Travis --lives_in--> Alabama` (0.81)

**Stage 5 — Inference:**
- Rule: transitive is_a
- `Travis --is_a--> human` + `human --is_a--> person` ⟹ `Travis --is_a--> person` (0.73)

**Stage 6 — Evidence packet:**
```
Seed nodes: [Travis]
Inference chain:
  [Direct retrieval] Travis via name_match
  [Inheritance] Travis --is_a--> human
  [Inference:transitive_is_a] Travis --is_a--> person
    (Travis --is_a--> human → human --is_a--> person)
Confidence mode: high_confidence
```

**Stage 7 — Response:**
```
Yes. Travis is a person.

Reasoning: Travis --is_a--> human → human --is_a--> person (confidence: 73%)
```

The inference chain appears in the **Inference tab** of the Evidence Panel in the web UI, color-coded by source type.
