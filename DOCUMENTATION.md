# Cognitive Architecture Documentation
### A Transparent, Inspectable Knowledge Graph Cognitive System

> [!IMPORTANT]
> **Core Premise:** Intelligence should not be locked inside model weights. Every fact the system knows, every relationship it has learned, every inference it draws, and every piece of evidence that shaped a response exists as an explicit, inspectable, human-readable structure.

---

## Table of Contents

1. [Philosophy & Design Principles](#philosophy--design-principles)
2. [High-Level Architecture](#high-level-architecture)
3. [The Four Memory Domains](#the-four-memory-domains)
4. [Input Routing & Question Safety Gate](#input-routing--question-safety-gate)
5. [The Knowledge Graph & Vault System](#the-knowledge-graph--vault-system)
6. [The NLP Parser (Factual Ingestion)](#the-nlp-parser-factual-ingestion)
7. [Retrieval & Context Expansion](#retrieval--context-expansion)
8. [The Inference Engine (Deterministic Reasoning)](#the-inference-engine-deterministic-reasoning)
9. [The Evidence Packet & Context Synthesis](#the-evidence-packet--context-synthesis)
10. [The Curiosity & Goal Engine](#the-curiosity--goal-engine)
11. [Social, Persona & Behavior Systems](#social-persona--behavior-systems)
12. [Response & Intent Caching](#response--intent-caching)
13. [CLI & Web UI Interfaces](#cli--web-ui-interfaces)
14. [Troubleshooting & Verification](#troubleshooting--verification)

---

## Philosophy & Design Principles

Unlike traditional LLM agents that rely on opaque weights or vector DB semantic search, this architecture treats the LLM purely as a **communication interface** rather than a knowledge database. 

### Traditional LLM Agents vs. This Architecture

| Aspect | Traditional Agent | This Architecture |
|---|---|---|
| **Storage** | Model weights / Raw text chunks | Typed nodes, explicit relationships, and attributes |
| **Memory** | Opaque context window | Readable Obsidian markdown files |
| **Reasoning** | Autoregressive generation | Deterministic inference walks + propagated confidence |
| **Learning** | In-context examples / Fine-tuning | Dynamic parsing, entity promotion, and edge creation |
| **Explainability**| Hallucination risk; "black box" | Complete audit trail via the **Evidence Packet** |

---

## High-Level Architecture

The flow of information through the system is strictly routed. There are no direct links from the user input to the LLM; everything goes through a pipeline of classification, retrieval, inference, and synthesis.

```mermaid
graph TD
    User([User Input]) --> Route{Routing Layer}
    
    %% Write Paths
    Route -- KNOWLEDGE --> Parser[NLP Parser]
    Route -- USER_UPDATE --> UserMod[User Profile Model]
    Route -- SELF_TEACH --> SelfMod[Self-Model]
    Route -- BEHAVIOR_UPDATE --> Conduct[Conduct Rules]
    
    Parser --> Graph[Knowledge Graph]
    UserMod --> Graph
    SelfMod --> Graph
    
    %% Read Paths
    Route -- QUESTION --> Retrieval[Retrieval Engine]
    Route -- GRAPH_QUERY --> Retrieval
    
    Graph --> Retrieval
    Retrieval --> Inf[Inference Engine]
    Inf --> Ev[Evidence Builder]
    Ev --> Synth[Prediction Engine / Synthesizer]
    Synth --> Output[Prose Response + Reasoning Path]
```

---

## The Four Memory Domains

A foundational design constraint is that **different kinds of knowledge must never share retrieval priority**. Four fully isolated memory domains are enforced at the architecture level:

| Domain | Persistence | Managed by | Never touched by |
|---|---|---|---|
| **Knowledge Graph** | `vault/entities/`, `vault/concepts/`, `vault/memories/` | `KnowledgeGraph`, `LearningEngine` | `SelfModel`, `SocialModel` |
| **Self Model** | `vault/meta/self_model.json` | `SelfModel` | `RetrievalEngine` |
| **User Model** | `vault/meta/user_model.json` | `SocialModel` | `RetrievalEngine` |
| **Conversation State** | In-memory only | `SocialModel` | Everything persisted |

Without this isolation, a question like `"who are you?"` could pull in user facts, or a social greeting like `"hey!"` could trigger knowledge graph writes. The routing layer enforces domain separation before any reads or writes occur.

---

## Input Routing & Question Safety Gate

Every incoming statement is evaluated by the routing layer in [routing.py](file:///c:/Users/travi/Downloads/cognitive_architecture/cognitive_architecture/cognitive_architecture/src/routing.py) to map the statement to its corresponding handler. 

### Question Safety Gate
To prevent questions (e.g. `"Does Travis have any dogs?"`) from being written to the vault as permanent factual nodes, the routing engine enforces a **Question Safety Gate**:
1. Checks if the query ends with `?` or starts with interrogative/auxiliary verbs (`who`, `what`, `where`, `when`, `why`, `how`, `does`, `do`, `is`, `are`, `can`, `could`, `will`, `would`, `should`, etc.).
2. Checks if the query matches interrogative grammatical structures.
3. Overrides the classification to `QueryRoute.QUESTION` and routes it to the read-only reasoning path, keeping the Knowledge Graph completely clean.

---

## The Knowledge Graph & Vault System

The persistent storage is a standard directory of Markdown files (referred to as the **Obsidian Vault**).
- Every node is represented by a `.md` file.
- The metadata of the node (type, tags, aliases, confidence, source) is stored as **YAML Frontmatter**.
- Outbound edges are defined as standard markdown list items mapping to targeted notes.

### Directory Structure
```
vault/
├── meta/
│   ├── self_model.json      # Dynamic self-attributes (name, creator, goals)
│   └── persona.json         # Evolvable persona attributes
├── Travis.md                # Node for Travis (user)
├── Chance.md                # Node for Chance (entity)
└── Dog.md                   # Node for Dog (concept)
```

### Node Example (`Chance.md`)
```markdown
---
node_type: entity
tags:
  - pet
  - animal
aliases:
  - Chancey
confidence: 0.9
source: user_observation
---

# Chance

- [[dog]] (is_a)
- [[white]] (color)
- [[black spots]] (marking)
```

---

## The NLP Parser (Factual Ingestion)

When a statement is classified as `KNOWLEDGE`, the system passes it to the NLP Parser in [nlp_parser.py](file:///c:/Users/travi/Downloads/cognitive_architecture/cognitive_architecture/cognitive_architecture/src/nlp_parser.py) to resolve pronoun references and decompose the statement:
1. **Pronoun Resolution**: Maps `"I"` / `"my"` to the current user's name, and `"you"` / `"your"` to `__self__`.
2. **Age Normalization**: Normalizes age-based descriptors (e.g. `"19"`, `"19 years old"`, `"19-year-old"`, `"19 year old"`) to a standard, canonical node name `"[age]_year_old"` at the root parser level before any matches or splits occur. This maps all occurrences to the same taxonomic parent.
3. **Triple Extraction**: Decomposes the sentence into structural triples:
   $$\text{(Subject, Relation, Object)}$$
4. **Observation Nodes**: Creates a `NodeType.MEMORY` node named `Observation: <Clean Statement>` representing the literal sentence. It is connected to each extracted concept/entity via `"mentions"` relationships. This prevents semantic loss for modifier adjectives (e.g., preserving `"a true companion"` as an observation, rather than splitting it to separate `"true"` and `"companion"` attributes).
5. **Entity Promotion & Merging**: If a temporary node (e.g. `Dog_1`) is given a proper name (e.g. `Luna`), the system promotes and renames the node, migrating all inbound and outbound edges from the placeholder node to the proper named entity.

---

## Retrieval & Context Expansion

The Retrieval Engine in [retrieval_engine.py](file:///c:/Users/travi/Downloads/cognitive_architecture/cognitive_architecture/cognitive_architecture/src/retrieval_engine.py) retrieves nodes and relationships relevant to the query concepts:
- **TF-IDF Keyword Ranking**: Analyzes content fields for query term frequencies.
- **Name and Tag Matching**: Boosts exact matches on node names and aliases.
- **Inter-topic Shortest Path**: If the query mentions multiple separate topics (e.g. `Travis` and `Chance`), the retrieval engine walks the graph to find the shortest path connecting them and scores all nodes along the path to ensure they are retrieved.
- **Context Expansion**: Walks outbound and inbound edges from retrieved seeds. The default `expansion_depth` is set to **3** to ensure that deep multi-hop inferences (e.g., Connor $\rightarrow$ 19_year_old $\rightarrow$ attributes) are reached.

---

## The Inference Engine (Deterministic Reasoning)

The Inference Engine in [inference_engine.py](file:///c:/Users/travi/Downloads/cognitive_architecture/cognitive_architecture/cognitive_architecture/src/inference_engine.py) runs logical rules at query time to derive transient, on-demand facts:

### Deterministic Logical Rules

1. **Transitive Taxonomic is_a**
   $$A \xrightarrow{\text{is\_a}} B \quad \land \quad B \xrightarrow{\text{is\_a}} C \implies A \xrightarrow{\text{is\_a}} C$$
2. **Attribute & Property Inheritance**
   $$A \xrightarrow{\text{is\_a}} B \quad \land \quad B \xrightarrow{\text{has\_a}} X \implies A \xrightarrow{\text{has\_a}} X$$
3. **Inverse Ownership**
   $$A \xrightarrow{\text{belongs\_to}} B \iff B \xrightarrow{\text{owns}} A$$
4. **Transitive Ownership Category Inheritance**
   $$A \xrightarrow{\text{owns}} B \quad \land \quad B \xrightarrow{\text{is\_a}} C \implies A \xrightarrow{\text{owns}} C$$
5. **Category Expectation Rule**
   $$A \xrightarrow{\text{is\_a}} B \quad \land \quad B \xrightarrow{\text{attribute/has\_a}} C \implies A \xrightarrow{\text{likely\_experiences}} C$$
   *Example: Connor is 19_year_old $\land$ 19_year_old has attribute self-discovery $\implies$ Connor likely_experiences self-discovery.*

### Confidence Propagation
Confidence scores ($C$) are mathematically multiplied along the logical path:
$$C_{\text{inference}} = \prod C_{\text{edges}}$$
*Example: Connor is 19_year_old (0.90) $\times$ 19_year_old attribute self-discovery (0.90) = Connor likely_experiences self-discovery (0.81 or 81%).*

---

## The Evidence Packet & Context Synthesis

All retrieved nodes, traversed edges, derived inferences, and confidence metrics are compiled into an **Evidence Packet** (`EvidencePacket` in [models.py](file:///c:/Users/travi/Downloads/cognitive_architecture/cognitive_architecture/cognitive_architecture/src/models.py)).

The Prediction Engine in [prediction_engine.py](file:///c:/Users/travi/Downloads/cognitive_architecture/cognitive_architecture/cognitive_architecture/src/prediction_engine.py) consumes this packet:
1. **Inference Context Merging**: Parses derived facts from `evidence.inference_chain` and merges them back into `subj_map` so they are available for natural language synthesis.
2. **Target Filtering**: Analyzes query intent to filter out irrelevant facts. (e.g. if the user asks `"What is Travis?"`, the engine filters out `Travis owns Chance` and only retains `Travis is a vibe coder`; if the user asks `"What can Connor expect?"`, it filters for `"likely_experiences"`).
3. **Boolean (Yes/No) Engine**: Evaluates direct and inferred facts to return direct positive/negative answers (e.g. `"Yes. Travis owns Chance."`).
4. **Natural Language Synthesis**: Synthesizes relationship categories into readable prose (e.g. `"Connor can expect self-discovery, independence, and future-planning."`).
5. **Reasoning Path Trace**: Appends the exact steps and propagated confidences for every derived fact used in the answer:
   ```markdown
   ### Reasoning Path
   • Connor --is_a--> 19_year_old
   • 19_year_old --attribute--> self-discovery
   **Conclusion**: Connor likely experiences self-discovery. Confidence: 81%
   ```

---

## The Curiosity & Goal Engine

### Curiosity Engine (`src/curiosity_engine.py`)

When the NLP parser creates an edge to a node that has no content — e.g. `Chance --is_a--> pitbull` when `pitbull` has never been defined — the curiosity engine registers a **knowledge gap** in `vault/meta/curiosity_properties.json`.

On the next relevant user exchange, the system appends a targeted learning question:
```
I don't currently have a definition for "pitbull."
How would you define it?
```

Once the user teaches the concept, the gap is marked `resolved`. This creates a directed learning loop: the system doesn't accept incomplete knowledge silently — it actively seeks the missing piece.

### Goal Engine (`src/goal_engine.py`)

Generates and tracks **internal learning objectives** based on graph state. Goals are stored in `vault/meta/goals.json` and evaluated after every graph write via `check_resolutions()`.

| Goal type | Trigger condition | Auto-resolves when |
|---|---|---|
| `conflict_resolution` | Two competing edges of the same relation exist on a node | Competing edge confidence drops below 0.15 |
| `confidence_boosting` | A node's confidence falls below 0.5 | Node confidence exceeds 0.5 |
| `property_gap` | An entity node (pet, person) lacks expected properties like breed or age | Relevant property edge is added |
| `concept_abstraction` | 3+ specific nodes share the same taxonomic parent | A summary concept node is created |

Goals surface as clarifying questions in responses — the system does not fabricate facts to resolve them.

---

## Social, Persona & Behavior Systems

### Persona (`src/persona.py`)

Six float traits (0.05–0.95) configure communication style, stored in `vault/meta/persona.json`:

`directness` · `curiosity` · `humor` · `skepticism` · `verbosity` · `warmth`

Traits adjust in real-time based on interaction signals (e.g. user requesting shorter responses reduces `verbosity`). Traits affect *how* the system speaks — never *what facts it states*.

### Social Model (`src/social_model.py`)

Classifies social inputs before routing and handles them without any knowledge graph access:

- **`SocialDetector`** — identifies greetings, farewells, thanks, compliments, emotional distress, wellbeing queries, introductions
- **`SocialResponder`** — generates contextual responses using only `SelfModel + UserModel + ConversationState`
- **`UserModel`** — stores the user's name and preferences in `vault/meta/user_model.json`
- **`ConversationState`** — in-memory session tracking (turn count, last topic, message history)

Emotional distress inputs (`"I'm really struggling"`) are routed to a dedicated empathy path and never fed into the retrieval pipeline.

### Behavior Model (`src/behavior_model.py`)

Stores explicit user conduct instructions in `vault/meta/behavior_model.json`. Triggered by inputs containing directive language (`always`, `never`, `you should`, `when you`). Injected into the prediction engine's system prompt alongside persona.

---

## Response & Intent Caching

To optimize performance and minimize API call latencies, the Orchestrator maintains two cache tables:
- **Intent Cache**: Caches the parsed semantic classification and targets of queries.
- **Response Cache**: Caches complete generated `ProcessingTrace` objects for identical read queries.
- **Invalidation Policy**: The cache is completely invalidated and cleared on *any* write action (e.g. adding a node, renaming a node, correcting a fact), ensuring strict consistency.
- **Latency Impact**:
  - Cold Query: `~4.5 ms` (Template Engine) / `~1200 ms` (Anthropic Engine)
  - Warm Cache Hit: `< 0.1 ms`

---

## CLI & Web UI Interfaces

### CLI Guide
Run the system interactively:
```powershell
python main.py
```
#### Interactive CLI commands:
- `:debug` — Toggle debug mode to inspect full Evidence Packets.
- `:stats` — Display graph node counts and relationship densities.
- `:consolidate` — Trigger a consolidation pass to resolve duplicate concept definitions.
- `:inspect <name>` — Perform a detailed lookup on a specific node and its edges.
- `:reset` — Archive notes, wipe models, and restore the assistant to a blank slate.
- `:engine [claude|template]` — Swap the active prediction engine.

### Web UI
Start the web dashboard:
```powershell
python start_web.py
```
Access the UI via your web browser at `http://localhost:8000`. The interface provides:
- Live chat interactions.
- Dynamic Knowledge Graph visualization (forces, nodes, and links).
- Dynamic Self-Model property editor.
- Live Evidence Packet inspector.

---

## Troubleshooting & Verification

The project includes a robust verification suite to prevent regressions during updates:
- **`test_category_expectation.py`**: Verifies age normalization, Category Expectation logic, 3-hop context expansion, and response formatting.
- **`test_inference_reasoning.py`**: Verifies Question Safety Gate, transitive taxonomical walks, target filtering, and confidence propagation.
- **`test_blank_slate.py`**: Verifies dynamic curiosity gaps and empty self-model bootstrapping.
- **`test_decomposed_queries.py`**: Verifies compound splitting and multi-query planning.
- **`test_retrieval_quality.py`**: Verifies verb parsing and TF-IDF search ranking.
- **`test_social.py`**: Verifies social distress and wellbeing classification.
- **`test_caching.py`**: Verifies read cache hits and invalidation on write.

To run the complete test suite:
```powershell
python test_category_expectation.py
python test_inference_reasoning.py
python test_blank_slate.py
python test_decomposed_queries.py
python test_caching.py
```
