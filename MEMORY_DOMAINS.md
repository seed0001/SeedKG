# Memory Architecture: The Four Isolated Domains
### How the Cognitive Architecture Keeps Different Kinds of Knowledge Separate

---

## The Core Problem

A knowledge system that stores everything in one place creates a fundamental ambiguity: when you ask *"who are you?"*, should the system search its fact database, its identity records, its user profile, or all three? When someone says *"hey, good morning"*, should that trigger a graph retrieval pass?

The answer to both is no — and enforcing that requires architectural isolation, not just routing logic.

This system divides its persistent memory into **four completely separate domains**. Each domain has its own storage format, its own access layer, and its own contract: no domain's data is ever read by another domain's retrieval system.

---

## The Four Domains

### 1. Knowledge Graph — Facts About the World

**Storage:** `vault/entities/`, `vault/concepts/`, `vault/memories/`  
**Format:** Obsidian markdown files with YAML frontmatter  
**Accessed by:** `RetrievalEngine`, `InferenceEngine`, `ContextExpander`  
**Written by:** `LearningEngine` (via NLP parser triples)

This is the primary knowledge store. Every fact the system has been taught lives here as a typed, linked node:

- **Entity nodes** — named individuals (`Travis`, `Chance`, `Alabama`)
- **Concept nodes** — abstract categories (`dog`, `mammal`, `pitbull`)
- **Memory nodes** — raw observations when structured triples can't be extracted

Nodes are connected by typed, confidence-weighted edges:

```
Chance --is_a--> pitbull      (confidence: 0.9)
Chance --attribute--> white   (confidence: 0.9)
Travis --owns--> Chance       (confidence: 0.9)
Travis --lives_in--> Alabama  (confidence: 0.9)
```

Every node is a human-readable `.md` file. You can open the vault in Obsidian and see the full graph with wikilink navigation.

**What does NOT go here:**
- The assistant's own identity (name, creator, purpose)
- The user's name or preferences  
- Conversation state (what we're currently talking about)

### 2. Self Model — The Assistant's Identity

**Storage:** `vault/meta/self_model.json`  
**Format:** JSON key-value store  
**Accessed by:** `SelfModel` class only  
**Never indexed by:** `RetrievalEngine`

The self-model stores who the assistant *is*, not what it *knows*. This distinction is critical: if the assistant's identity were stored as knowledge graph nodes, a query like `"who are you?"` would compete with fact retrieval for the same nodes.

Self-model attributes:

| Attribute | Set via | Example |
|---|---|---|
| `name` | `"your name is Seed"` | `"Seed"` |
| `version` | `"your version is 1.0"` | `"1.0"` |
| `created_by` | `"you were created by Travis"` | `"Travis"` |
| `purpose` | `"your purpose is X"` | `"transparent knowledge assistant"` |
| `role` | `"your role is X"` | `"cognitive operating system"` |
| Any custom key | `"your X is Y"` | freeform |

**Identity routing:** The routing layer detects self-queries (`"who are you?"`, `"what's your name?"`) and self-teach updates (`"your name is Seed"`) using separate regex patterns before any graph lookup occurs.

**Guard against false positives:** `"do you know what a dog is?"` contains `"you"` but is a capability question, not an identity question. A `_CAPABILITY_QUERY_RE` pattern catches these and routes them to knowledge retrieval instead of the self-model.

**History preservation:** When a self-attribute is updated, the old value is pushed into a `history` list. No identity data is permanently overwritten.

### 3. User Model — Who the User Is

**Storage:** `vault/meta/user_model.json`  
**Format:** JSON  
**Accessed by:** `SocialModel` class only  
**Never indexed by:** `RetrievalEngine`

The user model stores persistent facts about the person using the system — their name and preferences — so that social responses can be personalized without searching the knowledge graph.

Updated by `INTRODUCTION` social events:
```
"my name is Travis"  →  user_model.name = "Travis"
```

The `SocialResponder` reads this to address the user by name in greetings, farewells, and wellbeing responses. The `LearningEngine` uses it for pronoun resolution (`I / me / my → user_model.name`).

**Critical:** User identity is NOT stored as a knowledge graph entity. `Travis` exists as a knowledge node because facts have been taught about him (`Travis lives in Alabama`), not because he introduced himself. These are separate records that happen to share a name.

### 4. Conversation State — What Is Happening Right Now

**Storage:** In-memory only (resets on server restart)  
**Accessed by:** `SocialModel`, `SocialResponder`  
**Never persisted**

Tracks the current session:
- Turn count
- Last topic
- Message history (last N exchanges)
- Active social context (greeting → conversation → farewell flow)

Conversation state is used by `SocialResponder` to generate contextually appropriate responses without touching any persistent storage. When the server restarts, conversation state is lost by design — this is not a bug. Long-term relationship memory lives in the user model and knowledge graph.

---

## Why Isolation Matters: Failure Modes Without It

### Failure Mode 1: Identity Pollution

Without isolation, teaching `"you are a cognitive OS"` might create a concept node `cognitive OS` in the knowledge graph. Now a query like `"what is a cognitive OS?"` would find the node, but so would `"what are you?"` — competing with real identity data and producing confused answers.

**Solution:** Self-model writes go to `self_model.json` exclusively. The SELF_TEACH route never touches the knowledge graph.

### Failure Mode 2: Social Noise in the Graph

Without isolation, `"hey, good morning!"` might trigger the learning engine (greeting → teaching?) and create a node `good morning` with no meaningful edges. Over time, the graph fills with conversational noise.

**Solution:** `SocialDetector` classifies social inputs before routing. Social inputs bypass the graph entirely.

### Failure Mode 3: Retrieval Priority Collision

Without isolation, `"what do you know about me?"` (user query) would compete with `"what does Travis know?"` (knowledge query) — both searching the same store.

**Solution:** User queries go to `UserModel`; knowledge queries go to `RetrievalEngine`. The routing layer maps each input type to exactly one domain before any retrieval occurs.

---

## Routing — The Enforcement Layer

The routing layer in `src/routing.py` enforces domain separation. Every input is classified before any read or write occurs:

```
Input
  ↓
SOCIAL?       → SocialModel (User Model + Conversation State)
  ↓
SELF_QUERY?   → SelfModel (reads self_model.json)
  ↓
SELF_TEACH?   → SelfModel (writes self_model.json)
  ↓
USER_UPDATE?  → SocialModel (writes user_model.json)
  ↓
BEHAVIOR?     → BehaviorModel (writes behavior_model.json)
  ↓
QUESTION?     → RetrievalEngine → InferenceEngine → Evidence → LLM
  ↓
KNOWLEDGE?    → NLP Parser → LearningEngine → KnowledgeGraph
```

No path crosses domains. The routing classification is final.

---

## Confidence and Trust Across Domains

Each domain has its own confidence semantics:

| Domain | Confidence source | Decay |
|---|---|---|
| Knowledge Graph | Edge confidence (0–1), reinforced on repetition | Old edges demoted (×0.2) on correction |
| Self Model | Always 1.0 (user-set identity is authoritative) | Old value pushed to history |
| User Model | Always 1.0 (user statements about themselves are authoritative) | Overwritten on update |
| Conversation State | N/A (ephemeral) | Resets on restart |

---

## Summary

The four-domain architecture is not a naming convention — it is an enforced structural constraint. Each domain has exactly one writer, exactly one reader class, and a routing rule that directs all relevant input types to it before any other processing occurs. This makes the system's behavior predictable, auditable, and free of the cross-contamination that would make identity, social, and knowledge retrieval unreliable.
