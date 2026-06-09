# Autonomous Systems: Curiosity, Goals & Gamification
### The Proactive Intelligence Layer

---

## Overview

Most knowledge systems are purely reactive: they wait for input, process it, and respond. This architecture adds a **proactive intelligence layer** that actively monitors the state of its own knowledge, identifies gaps and contradictions, generates internal objectives, and guides the user toward filling them.

This layer has three components: the **Curiosity Engine** (what don't I know?), the **Goal Engine** (what should I learn next?), and **Gamification** (how is learning progress tracked?).

---

## The Curiosity Engine

**File:** `src/curiosity_engine.py`  
**Persistence:** `vault/meta/curiosity_properties.json`

### What it does

Every time the NLP parser creates an edge pointing to a concept that has no body content, the curiosity engine registers a **knowledge gap**. A gap represents a concept the system knows *exists* (because something has been taught that references it) but doesn't yet *understand* (because no definition has been given for it).

**Example:**
```
User teaches: "Chance is a pitbull"
Graph write:  Chance --is_a--> pitbull

Curiosity engine checks: does "pitbull" have content?
→ pitbull node exists but has no body text
→ Gap registered: "pitbull"
```

### Gap format

Gaps are stored as a list in `curiosity_properties.json`:
```json
{
  "pitbull": "unresolved",
  "Oklahoma": "resolved",
  "animal shelter": "resolved"
}
```

### Generating learning questions

When the next relevant user exchange occurs and the gap is still unresolved, the system appends a targeted question to its response:

```
I don't currently have a definition for "pitbull."
How would you define it?
```

This is not a random question — it is specifically tied to a concept that was referenced in recent teaching. The system is asking about something it genuinely needs to understand to reason accurately.

### Gap resolution

Once the user teaches the concept (`"pitbull is a dog breed"`), the gap is marked `resolved`. The system stops asking about it. If the user never fills the gap, it remains available for future prompting but doesn't block other functionality.

### Preventing duplicate gaps

`register_gap()` checks for duplicates before adding. Articles (`a`, `an`, `the`) are stripped. Gaps shorter than 2 characters are discarded. Concepts already in `resolved` state are not re-registered.

### `check_graph_gaps()`

Called after retrieval to scan the full set of retrieved and neighboring nodes for missing schema properties. This goes beyond just new edge targets — it proactively checks whether retrieved entities have expected fields based on their type:

- **Pet entities** without a breed edge → register breed gap
- **Pet entities** without an age edge → register age gap

---

## The Goal Engine

**File:** `src/goal_engine.py`  
**Persistence:** `vault/meta/goals.json`

### What it does

Where the curiosity engine tracks missing concepts, the goal engine tracks **structural problems and opportunities** in the knowledge graph. It generates internal learning objectives and monitors whether they've been resolved.

Goals are more abstract than gaps: they represent conditions like *"these two things contradict each other and need clarification"* or *"this node cluster is mature enough to be abstracted into a parent concept"*.

### Goal types

**`conflict_resolution`**

Triggered when a node has two or more competing edges of the same relation type — meaning contradictory facts have been taught.

```
Example: "dogs are mammals" and "dogs are reptiles" both taught
→ Goal: "Resolve conflicting information about Dogs's is_a."
```

The goal surfaces as a clarifying question to the user: `"I have conflicting information about what dogs are. Can you clarify?"`. It auto-resolves when one of the competing edges drops below 0.15 confidence (typically via a correction with `"Actually, ..."`).

**`confidence_boosting`**

Triggered when a node's confidence falls below 0.5 — meaning the system has little certainty about this fact and needs reinforcement.

```
Example: A node created from a tentative or single-occurrence teaching
→ Goal: "Verify the information about [concept]."
```

Auto-resolves when the node's confidence rises above 0.5 (e.g., the fact is repeated or confirmed by the user).

**`property_gap`**

Triggered when an entity node is missing expected properties based on its type. Currently checked for:
- **Pet entities** without a breed relationship
- **Pet entities** without an age relationship

```
Example: Chance exists as a dog entity but has no breed edge
→ Goal: "Find out the breed of Chance."
```

Surfaces as: `"I don't know Chance's breed yet. What breed is Chance?"`. Auto-resolves when the property edge is added.

**`concept_abstraction`**

Triggered when three or more specific nodes all share the same taxonomic parent — indicating that a summary concept node might be useful.

```
Example: golden retriever, labrador, pitbull all have is_a dog
→ Goal: "Create an abstraction node for the dog breeds concept."
```

This is the most ambitious goal type — it represents the system recognizing that its knowledge is mature enough in a domain to need a higher-level organizing concept.

### Goal lifecycle

```
check_graph_state()   → evaluates graph for triggering conditions
add_goal()            → creates new goal if condition met
[user interaction]    → system uses goal in response generation
check_resolutions()   → checks if triggering condition resolved
resolve_goal()        → marks goal as resolved, stops surfacing
```

`check_resolutions()` runs after every graph write. This means goals auto-resolve in real-time as the user teaches — no manual goal management is needed.

### Goal persistence

Goals survive server restarts. A conflict that was detected on Monday is still tracked on Wednesday. Resolved goals remain in the JSON with `"status": "resolved"` for auditability.

### Goal storage format

```json
{
  "id": "8a1c715e-57eb-494e-9de9-48f4e102936c",
  "description": "Resolve conflicting information about Dogs's has a.",
  "goal_type": "conflict_resolution",
  "target_node": "Dogs",
  "status": "resolved",
  "created_at": "2026-06-06T12:15:49.919880",
  "metadata": {
    "relation": "has_a",
    "targets": ["<node_id_1>", "<node_id_2>"]
  }
}
```

---

## How Curiosity and Goals Surface in Conversation

Neither the curiosity engine nor the goal engine generates standalone messages — they augment normal responses. The flow:

1. User asks a question
2. Reasoning pipeline produces an answer
3. Orchestrator checks for active gaps and goals relevant to the query topic
4. If found: the gap question or goal prompt is appended to the response

This means the system asks one focused question per turn, not a list. The question is always connected to the current conversation topic, making it feel natural rather than interrogative.

**Example interaction:**
```
User:    "What do you know about Chance?"
System:  "Chance is a white pitbull adopted from an animal shelter in Oklahoma.
          Travis owns him.

          I don't currently have a definition for 'pitbull.'
          How would you describe the breed?"

User:    "Pitbulls are a medium-sized dog breed known for loyalty and strength."
System:  "Got it. Pitbull is now defined as a dog breed.
          [Gap resolved. Node content written to vault/concepts/pitbull.md]"
```

---

## Gamification

**Persistence:** `vault/meta/gamification.json`

The gamification system tracks learning progress and provides feedback that makes graph growth feel tangible.

### Points

Every action that adds to the knowledge graph earns points:

| Action | Points |
|---|---|
| Teach a new concept node | +10 per node |
| Add a new relationship (edge) | +5 per edge |
| Correct an existing fact | +15 |
| Ask a question | +2 |
| Deep graph traversal | +1 per hop (max 5) |

Points are awarded immediately and included in the API response `gamification` block. The web UI displays a green `+N pts` chip on each response that earned points.

### Levels

| Points | Level | Icon |
|---|---|---|
| 0 | Novice | ⚪ |
| 50 | Apprentice | 🔵 |
| 150 | Scholar | 🟣 |
| 400 | Sage | 🟡 |
| 900 | Oracle | 🔴 |
| 2000 | Architect | ⭐ |

### Why gamification matters architecturally

The gamification system serves a dual purpose:

1. **User feedback** — makes it immediately obvious that a teach event was successfully processed and how much the graph grew
2. **Graph health metric** — the combination of points, level, and stats (`concepts_taught`, `queries_made`, `corrections_made`) gives a snapshot of how well-populated and well-maintained the knowledge graph is

A system with 2000+ points and Oracle/Architect level has a rich, diverse, well-corrected graph. A Novice-level system may not yet have enough knowledge to reason meaningfully about complex queries.

### API integration

Every `POST /api/process` response includes a `gamification` block:

```json
{
  "gamification": {
    "points": 145,
    "earned": 35,
    "level": "Scholar",
    "level_icon": "🟣",
    "next_threshold": 150,
    "concepts_taught": 12,
    "queries_made": 47,
    "corrections_made": 3
  }
}
```

`GET /api/gamification` returns the full current stats without requiring a process call.

---

## The Feedback Loop

These three systems — curiosity, goals, and gamification — create a positive feedback loop:

```
User teaches something new
    ↓
Graph grows → gamification awards points
    ↓
New edges point to undefined concepts → curiosity gaps registered
    ↓
New entity properties missing → goal engine generates property gap
    ↓
System asks targeted questions in next response
    ↓
User answers → more teaching → more graph growth → repeat
```

The system becomes progressively more capable and specific in its knowledge through this loop. The curiosity and goal engines ensure that growth is *directed* — the system doesn't just accumulate facts, it identifies what it needs to know next to reason more accurately.
