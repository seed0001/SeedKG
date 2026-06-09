# Social & Persona Systems
### How the Architecture Handles Identity, Personality, and Human Conversation

---

## Overview

A knowledge system that treats every input as a fact-retrieval problem will fail at being useful. `"How are you?"` is not a graph query. `"Hey!"` is not a teaching statement. `"I'm really struggling today"` is not a request for information.

This architecture handles the human layer of conversation through three separate systems that operate independently of the knowledge graph: **the Social Model** (detecting and responding to social interaction), **the Self Model** (maintaining assistant identity), and **the Persona** (shaping communication style). A fourth system, the **Behavior Model**, stores explicit conduct rules.

---

## The Social Model

**File:** `src/social_model.py`  
**Isolation contract:** Reads from `UserModel` and `ConversationState` only. Never accesses the knowledge graph.

### SocialDetector

Classifies inputs as social interactions before they reach the routing layer. Uses regex pattern matching — fast, deterministic, no LLM call needed.

| Social type | Example inputs | Detection method |
|---|---|---|
| `GREETING` | "hey!", "good morning", "howdy" | `_GREETING_RE` |
| `FAREWELL` | "bye", "see you", "catch you later" | `_FAREWELL_RE` |
| `THANKS` | "thanks", "appreciate it", "ty" | `_THANKS_RE` |
| `WELCOME` | "you're welcome", "no problem" | `_WELCOME_RE` |
| `INTRODUCTION` | "my name is Travis" | `_INTRODUCTION_RE` |
| `USER_QUERY` | "what is my name?", "do you know me?" | `_USER_QUERY_RE` |
| `WELLBEING_QUERY` | "how are you?", "how's it going?" | `_WELLBEING_QUERY_RE` |
| `WELLBEING_RESP` | "I'm fine, thanks", "doing well" | `_WELLBEING_RESP_RE` |
| `SOCIAL_ACK` | "nice to meet you", "ok", "sure" | `_SOCIAL_ACK_RE` |
| `COMPLIMENT` | "great job", "well done" | `_COMPLIMENT_RE` |
| `EMOTIONAL_DISTRESS` | "I'm really struggling", "I don't feel good" | `_EMOTIONAL_DISTRESS_RE` |

### Emotional Distress — Special Handling

Emotional distress detection is separated from the standard routing flow. The `_EMOTIONAL_DISTRESS_RE` pattern is broad and catches:

- Direct distress statements: `"I'm hurting"`, `"I feel terrible"`, `"I'm exhausted"`
- Indirect negative states: `"I don't feel good"`, `"not doing well"`
- Temporal struggle: `"having a rough day"`, `"having a hard time"`
- Interpersonal frustration: `"why won't you listen"`

When emotional distress is detected, the `SocialResponder` uses a dedicated empathy path — no knowledge graph retrieval, no evidence packet, no gamification points. The response is warm and supportive, asking how the system can help.

This ensures the system never responds to `"I'm really struggling"` with a knowledge graph lookup result.

### SocialResponder

Generates responses for all social interaction types using only `SelfModel + UserModel + ConversationState`. Template-based responses are personalized with the user's name (if known) and the assistant's name.

**Example — Greeting with known user name:**
```
User:   "hey!"
System: "Hey, Travis! Good to hear from you.
         Last time we talked about Chance and his breed history.
         What are we getting into today?"
```

The `"last time we talked about"` reference comes from `ConversationState.last_topic` — not from a graph query.

### UserModel

Persists the user's name and basic preferences in `vault/meta/user_model.json`. Updated when a `INTRODUCTION` social event is detected (`"my name is Travis"`).

**Note on the distinction between UserModel and the knowledge graph:** `Travis` exists as a knowledge graph node because facts have been taught about him (`Travis lives in Alabama`, `Travis owns Chance`). He also exists in `UserModel` because he introduced himself. These are separate records that happen to share a name. The knowledge graph stores *what is known about Travis*. The UserModel stores *that Travis is the current user*.

### ConversationState

In-memory session tracking — resets on server restart by design.

| Field | Type | Contents |
|---|---|---|
| `turn_count` | int | Total exchanges this session |
| `last_topic` | str | Most recent subject discussed |
| `message_history` | list | Last N message/response pairs |
| `active_social_type` | SocialType | Current conversation register |

---

## The Self Model

**File:** `src/self_model.py`  
**Persistence:** `vault/meta/self_model.json`  
**Isolation contract:** Never stored as a KnowledgeNode. Never indexed by the RetrievalEngine.

### What it stores

The assistant's own identity — distinct from anything it knows about the world:

| Attribute | Set via | Example |
|---|---|---|
| `name` | `"your name is Seed"` or `"call you Seed"` | `"Seed"` |
| `version` | `"your version is 1.0"` | `"1.0"` |
| `created_by` | `"you were created by Travis"` | `"Travis"` |
| `purpose` | `"your purpose is X"` | `"transparent knowledge assistant"` |
| `role` | `"your role is X"` | `"cognitive operating system"` |
| Custom attributes | `"your X is Y"` | Freeform |

### Query detection

`_SELF_QUERY_RE` detects identity questions:
- `"who are you?"` → reads name, role, purpose
- `"what's your name?"` → reads name
- `"who made you?"` → reads created_by
- `"tell me about yourself"` → reads all attributes

`_CAPABILITY_QUERY_RE` prevents false positives. `"do you know what a dog is?"` contains `"you"` but is a capability question routed to knowledge retrieval — not an identity query.

The distinction: does the input ask *what the assistant is*, or *whether the assistant can do something*? The former goes to SelfModel. The latter goes to the knowledge pipeline.

### Attribute routing

`_ATTR_PATTERNS` is a prioritized list of regex patterns that extract specific attributes from teach statements:

```python
(r'\byour\s+name\s+is\s+(.+)', "name"),
(r'\byou\s+(?:are\s+)?called\s+(.+)', "name"),
(r'.*?\bcall\s+you\s+([A-Za-z]+)', "name"),
(r'.*?\bchange\s+your\s+name\s+to\s+([A-Za-z]+)', "name"),
(r'\byour\s+version\s+is\s+(.+)', "version"),
(r'\byou\s+(?:were\s+)?(?:created|built|made)\s+by\s+(.+)', "created_by"),
(r'\byour\s+purpose\s+is\s+(.+)', "purpose"),
(r'\byour\s+role\s+is\s+(.+)', "role"),
(r'\byou\s+(?:are|is)\s+a\s+(.+)', "description"),
(r'\byour\s+(.+?)\s+is\s+(.+)', "__generic__"),  # freeform catch-all
```

### History preservation

When any attribute is updated, the old value is pushed into a `history` list with a timestamp and source. No identity data is permanently overwritten — all versions are recoverable.

```json
{
  "name": {
    "value": "Seed",
    "history": [
      {"old_value": "Assistant", "replaced_at": "2026-06-05T09:30:00", "source": "user_input"}
    ]
  }
}
```

---

## The Persona

**File:** `src/persona.py`  
**Persistence:** `vault/meta/persona.json`

### Six personality traits

Six continuous float values (0.05–0.95) define how the assistant communicates:

| Trait | Low end | High end |
|---|---|---|
| `directness` | Hedging, exploratory, diplomatic | Blunt, confident, decisive |
| `curiosity` | Accepts answers, rarely asks follow-ups | Always probes deeper, asks follow-up questions |
| `humor` | Serious, formal, professional | Playful, self-aware, uses light humor |
| `skepticism` | Trusts readily, accepts claims | Questions evidence, asks for verification |
| `verbosity` | Terse, minimal, bullet-point | Elaborate, detailed, full paragraphs |
| `warmth` | Neutral, clinical, transactional | Empathetic, personable, emotionally engaged |

**Current defaults:**
```json
{
  "directness": 0.7,
  "curiosity": 0.75,
  "humor": 0.2,
  "skepticism": 0.5,
  "verbosity": 0.5,
  "warmth": 0.65
}
```

### Real-time adjustment

Traits adjust automatically based on **interaction signals** detected during conversation:

| Signal | Adjustment |
|---|---|
| `user_requested_shorter` | `verbosity -= 0.1` |
| `user_requested_longer` | `verbosity += 0.1` |
| `user_expressed_confusion` | `directness -= 0.05`, `verbosity += 0.05` |
| `positive_engagement` | `warmth += 0.05` |

Signal history is recorded in `persona.json` for auditability.

### How persona affects responses

Persona traits are injected into the prediction engine's Block 3 prompt as behavioral constraints. They affect **communication style only** — never factual content.

A high-verbosity, high-warmth response to `"What is Chance?"` might be:
```
Chance is a really interesting one! He's a white pitbull — Travis's dog —
adopted from an animal shelter in Oklahoma. Sweet disposition, apparently.
Travis has taught me quite a bit about him.
```

A low-verbosity, high-directness response to the same query:
```
Chance: white pitbull, owned by Travis, adopted from Oklahoma.
```

The facts are identical. The delivery differs.

### API access

```bash
# Get current persona
GET /api/persona

# Update a trait
POST /api/persona
{"trait": "verbosity", "value": 0.3}
```

---

## The Behavior Model

**File:** `src/behavior_model.py`  
**Persistence:** `vault/meta/behavior_model.json`

### What it stores

Explicit conduct instructions from the user — rules about *how* the system should behave in specific situations:

```json
[
  {
    "type": "behavior_rule",
    "category": "general_conduct",
    "rule": "when you say hello, you should always include a summary of what you last remember talking about",
    "created_at": "2026-06-05T09:33:18"
  },
  {
    "type": "behavior_rule",
    "category": "verbosity",
    "rule": "be brief",
    "created_at": "2026-06-05T09:40:00"
  }
]
```

### Routing

Triggered by the `BEHAVIOR_UPDATE` route. Detection heuristics look for directive language:
- `always`, `never`, `you should`, `when you`, `make sure you`
- Verbosity words: `brief`, `short`, `concise`
- Politeness words: `polite`, `friendly`, `kind`
- Fallback indicators: `unsure`, `uncertain`, `what to say`, `don't know`

Rules are injected into the prediction engine's system prompt on every call, acting as additional constraints layered on top of the base persona.

---

## How These Systems Work Together

These four systems — Social Model, Self Model, Persona, Behavior Model — form the **human interface layer** of the architecture:

```
User input
    ↓
SocialDetector
    ├── SOCIAL?      → SocialResponder (UserModel + ConversationState)
    └── NOT SOCIAL?  → Routing layer
                          ↓
                     Self query?     → SelfModel
                     Self teach?     → SelfModel
                     Knowledge?      → RetrievalEngine (graph)
                              ↓
                         [Evidence assembled]
                              ↓
                    PredictionEngine
                         receives:
                         • Evidence packet
                         • SelfModel (identity context)
                         • Persona traits
                         • Behavior rules
                              ↓
                         Response
```

The prediction engine is the only place where all four systems converge — and it receives them as separate prompt blocks that are never mixed together. Identity context never contaminates fact context. Persona traits never modify what facts are stated. Behavior rules never override knowledge graph evidence.
