"""
Input Routing and Classification Layer.
Categorizes user inputs into:
  - SOCIAL
  - QUESTION
  - KNOWLEDGE
  - SELF_TEACH
  - USER_UPDATE
  - BEHAVIOR_UPDATE
  - COMMAND
"""
from __future__ import annotations

import re
from typing import Optional
from .models import QueryRoute, StatementCategory, ConversationMode

# Reject Questions: starts/contains interrogatives or ends with ?
_INTERROGATIVE_RE = re.compile(
    r'\b(?:who|what|where|when|why|how|which)\b',
    re.I,
)

# Question words/auxiliaries to check context in statement splitting
_QUESTION_WORDS_RE = re.compile(
    r'\b(?:who|what|where|when|why|how|which|whether|if|do|does|did|can|could|will|would|should)\b',
    re.I,
)

# Reject Conversation Acts: hello, hi, good morning, good evening, thanks, thank you, nice to meet you, goodbye
_CONVERSATION_ACT_RE = re.compile(
    r'\b(?:hello+|hi+|good\s+morning|good\s+evening|thanks|thank\s+you|nice\s+to\s+meet\s+you|goodbye)\b',
    re.I,
)

# Reject Instructions: starts with: you should, please, try to, when you, whenever you, if you, don't, do not, always, never
_INSTRUCTION_PREFIX_RE = re.compile(
    r'^\s*(?:you\s+should|please|try\s+to|when\s+you|whenever\s+you|if\s+you|don\'?t|do\s+not|always|never)\b',
    re.I,
)

# User name introduction patterns
_USER_INTRO_MY_RE = re.compile(
    r'\b(?:my\s+name\s+is|call\s+me|you\s+(?:can\s+)?call\s+me|people\s+call\s+me|everyone\s+calls\s+me)\s+[A-Za-z]',
    re.I,
)
_USER_INTRO_IM_RE = re.compile(
    r"\b(?:[iI]\'?m|[iI]\s+am)\s+[A-Z]",
)

# User profile updates (e.g. "my favorite color is blue", "I live in Seattle", "I am a coder")
_USER_MODEL_RE = re.compile(
    r'^\s*(?:my\s+(?:[a-zA-Z\s]+?)\s+(?:is|are|was|were)\b|i\s+(?:have|like|love|live|work|hate|prefer|am\s+a|am\s+an)\b)',
    re.I,
)

# Preference / consent / opinion queries.
# NOTE: "what do you think" is intentionally excluded here — it's too ambiguous and fires
# as a conversational filler at the end of longer inputs. It is only a preference query
# when the input is short (≤6 words) and consists almost entirely of that phrase,
# which is handled by _is_standalone_preference() in classify_input().
_PREFERENCE_QUERY_RE = re.compile(
    r'\b(?:would\s+that\s+be\s+okay\s+with\s+you|'
    r'do\s+you\s+like\s+that|'
    r'would\s+you\s+prefer|'
    r'are\s+you\s+okay\s+with|'
    r'would\s+you\s+rather|'
    r'do\s+you\s+want\s+that|'
    r'what\s+would\s+you\s+prefer|'
    r'(?:can\s+i|would\s+it\s+be\s+okay\s+if\s+i|is\s+it\s+okay\s+if\s+i)\s+change\s+your\s+name|'
    r'change\s+your\s+name\??)\b',
    re.I,
)

# "what do you think" as a standalone preference/opinion query (short input only).
# This prevents it from triggering as a trailing conversational filler in longer sentences.
_WHAT_DO_YOU_THINK_RE = re.compile(
    r'^\s*(?:(?:so|well|and|but|ok|okay|alright|right|now)\s+)?what\s+do\s+you\s+think\s*\??\s*$',
    re.I,
)

# Introspection queries — asking the system about its own curiosity, goals, or interests.
# These should route to the CuriosityEngine + GoalEngine, NOT to graph retrieval.
_INTROSPECTION_RE = re.compile(
    r'\b(?:'
    r'what\s+(?:topics?|things?|subjects?|areas?)\s+(?:would\s+you|do\s+you|are\s+you\s+(?:most\s+)?curious|would\s+you\s+like\s+to)\s+(?:learn|know|explore|research|study|discuss)|'
    r'what\s+(?:would\s+you\s+like\s+to|do\s+you\s+want\s+to|are\s+you\s+curious\s+to)\s+(?:learn|know|explore|research|study)|'
    r'what\s+are\s+you\s+curious\s+about|'
    r'what\s+(?:are\s+your|do\s+you\s+have\s+any)\s+(?:learning\s+)?goals|'
    r'what\s+(?:gaps?|holes?|questions?)\s+do\s+you\s+(?:have|see|notice)|'
    r'what\s+don\'?t\s+you\s+(?:know|understand)\s+(?:yet|about)|'
    r'what\s+(?:would\s+you\s+like\s+(?:me\s+to\s+teach|to\s+know\s+more)|do\s+you\s+wish\s+you\s+knew)|'
    r'what\s+(?:interests?|topics?)\s+(?:do\s+you\s+have|are\s+you\s+(?:interested\s+in|drawn\s+to))|'
    r'(?:(?:give\s+me\s+|i\s+(?:want|need|would\s+like)\s+)?a\s+list\s+of\s+topics?\s+(?:that\s+)?(?:you|you\'?d)\s+(?:like|want|would\s+like)\s+to\s+(?:learn|know|explore|research|discuss|talk\s+about))|'
    r'(?:topics?\s+(?:that\s+)?(?:you|you\'?d)\s+(?:like|want|would\s+like)\s+to\s+(?:learn|know|explore|research|discuss|talk\s+about))|'
    r'(?:what\s+(?:topics?|things?)\s+(?:would|do)\s+you\s+(?:like|want)\s+(?:me\s+)?to\s+(?:research|look\s+up|find|explore)\s+(?:for\s+you)?)'
    r')\b',
    re.I,
)

# Knowledge offers (invitations to learn)
_KNOWLEDGE_OFFER_RE = re.compile(
    r'\b(?:would\s+you\s+like\s+to\s+know|'
    r'i\s+can\s+tell\s+you|'
    r'i\s+can\s+explain|'
    r'would\s+you\s+like\s+me\s+to\s+explain|'
    r'i\s+know\s+what\s+that\s+is|'
    r'i\s+can\s+teach\s+you|'
    r'want\s+to\s+learn|'
    r'would\s+you\s+like\s+to\s+know\s+what\s+a\b)\b',
    re.I,
)

# Checks for "would you like to know" / "would you like to know?" / "would you like me to explain?"
_KNOWLEDGE_OFFER_SHORT_RE = re.compile(
    r'^\s*would\s+you\s+like\s+to\s+know\s*\??\s*$',
    re.I,
)

# Explicit teaching commands
_EXPLICIT_TEACH_RE = re.compile(
    r'\b(?:learn\s+that|remember\s+that|note\s+that|store\s+this)\b',
    re.I,
)

# Explicit self update patterns
_SELF_TEACH_EXPLICIT_RE = re.compile(
    r'\b(?:your\s+name\s+is|you\s+(?:are\s+)?called|your\s+version\s+is|'
    r'you\s+(?:were\s+)?(?:created|built|made)\s+by|your\s+creator\s+is|'
    r'your\s+purpose\s+is|your\s+role\s+is|you\s+are\s+a|'
    r'call\s+you\s+(?!(?:back|later|tomorrow|tonight|soon|again|sometimes|maybe|when|if|then|after|before|up|now|a|the)\b)[A-Za-z]+|'
    r'change\s+your\s+name\s+to\s+[A-Za-z]+|'
    # Require a real name (capitalized word) as the creator — never an interrogative pronoun
    r'(?!(?:who|what|where|when|how|why)\b)[A-Z][A-Za-z]+\s+created\s+you)\b',
    re.I,
)

# Compliments / praise directed at the assistant
_COMPLIMENT_RE = re.compile(
    r'\b(?:proud\s+of\s+you|good\s+job|well\s+done|great\s+job|nicely\s+done|'
    r'you(?:\'re|\s+are)\s+(?:amazing|awesome|great|fantastic|excellent|brilliant|incredible|wonderful|impressive)|'
    r'i\s+(?:really\s+)?(?:love|like|enjoy|appreciate)\s+(?:you|what\s+you|how\s+you)|'
    r'that\s+(?:was|is)\s+(?:amazing|awesome|great|fantastic|impressive|perfect|brilliant)|'
    r'you\s+(?:did|have\s+done)\s+(?:a\s+)?(?:great|amazing|fantastic|excellent|good|wonderful)\s+(?:job|work)|'
    r'i(?:\'m|\s+am)\s+(?:very\s+)?(?:impressed|happy\s+with\s+you|pleased\s+with\s+you|proud))',
    re.I,
)

# Auxiliary-verb questions — "do you X", "can you X", "will you X", etc.
# These are always questions even without a trailing ?
_AUX_QUESTION_RE = re.compile(
    r'^\s*(?:do|does|did|can|could|will|would|should|shall|may|might|must'
    r'|have|has|had|are|is|was|were)\s+(?:you|i|we|they|he|she|it)\b',
    re.I,
)

# Explicit plans query (routed to social)
_SOCIAL_PLAN_RE = re.compile(
    r'\b(?:what\s+would\s+you\s+like\s+to\s+do|what\s+are\s+your\s+plans|what\s+do\s+you\s+want\s+to\s+do)\b',
    re.I,
)

# Task execution: imperative action phrases that trigger procedure cards
# Matches "run X", "execute X", "do X", "generate X", "compile X", "send X", "create X", etc.
# Must start with an action verb (not a question, not a teaching statement).
_TASK_EXECUTION_RE = re.compile(
    r'^\s*(?:run|execute|do|perform|generate|compile|send|create|build|launch|start|'
    r'trigger|process|make|produce|write|deploy|export|publish|check|fetch|pull|push|'
    r'open|close|archive|delete|move|copy|rename|update|sync|import|calculate|'
    r'schedule|log|record|save|load|read|summarize|analyze|review)\b',
    re.I,
)

# Conversational context patterns
_CONVERSATIONAL_CONTEXT_RE = re.compile(
    r'\b(?:i\'?m\s+(?:hungry|tired|sleepy|bored|sad|happy|angry|exhausted|busy|sick|full)|'
    r'i\s+am\s+(?:hungry|tired|sleepy|bored|sad|happy|angry|exhausted|busy|sick|full)|'
    r'i\s+(?:went|go|going|eat|ate|had|feel|felt|want|needs?)\b)',
    re.I,
)


def split_statements(text: str) -> list[str]:
    """
    Split user input into individual claims or statements based on punctuation and phrase boundaries.
    """
    # Normalize spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    # First, split by punctuation: . ! ? ;
    parts = re.split(r'[.!?;]+\s*', text)
    parts = [p.strip() for p in parts if p.strip()]
    
    # Split each part on commas followed by a clause pronoun lookahead
    comma_split_parts = []
    for part in parts:
        comma_split_parts.extend(re.split(r'\s*,\s*(?=(?:he|she|it|his|its|her|hers|their|they|i|my|you|who|whose)\b)', part, flags=re.I))
    parts = [p.strip() for p in comma_split_parts if p.strip()]

    # Split each part on coordinating conjunctions followed by a clause lookahead
    conj_split_parts = []
    for part in parts:
        conj_split_parts.extend(re.split(
            r'\s+(?:and|or)\s+(?=(?:who|what|where|when|why|how|which|whose|whom|he|she|it|they|we|i|you|his|her|their|its|my|your|is|are|was|were|do|does|did|can|could|will|would|should|has|have|had)\b)',
            part,
            flags=re.I
        ))
    parts = [p.strip() for p in conj_split_parts if p.strip()]
    
    split_patterns = [
        r'\bmy\s+name\s+is\b',
        r'\bi\s+live\s+in\b',
        r'\bi\s+created\s+you\b',
        r'\byou\s+were\s+created\b',
        r'\byour\s+creator\s+is\b',
        r'\blearn\s+that\b',
        r'\bremember\s+that\b',
        r'\bnote\s+that\b',
        r'\bstore\s+this\b',
        r'\bmy\s+favorite\b',
        r'\bi\s+have\s+a\b',
        r'\bi\s+am\b',
    ]
    
    final_parts = []
    for part in parts:
        indices = []
        for pat in split_patterns:
            for match in re.finditer(pat, part, re.IGNORECASE):
                start = match.start()
                if start > 0:
                    if part[start-1].isspace():
                        # Do not split if the matched pattern is preceded by a question context in the current clause
                        prefix = part[0:start]
                        last_clause = re.split(r',|\band\b|\bbut\b|\bor\b', prefix)[-1]
                        if not _QUESTION_WORDS_RE.search(last_clause):
                            indices.append(start)
                        
        if not indices:
            final_parts.append(part)
        else:
            indices.sort()
            last_idx = 0
            for idx in indices:
                sub = part[last_idx:idx].strip()
                if sub:
                    final_parts.append(sub)
                last_idx = idx
            sub = part[last_idx:].strip()
            if sub:
                final_parts.append(sub)
                
    return final_parts


def classify_input(
    text: str,
    identity_resolver = None,
    social_detector = None,
) -> QueryRoute:
    """
    Classify input text according to strict domain rules.
    """
    clean_text = text.strip()
    
    # 1. COMMAND detection: slash commands or direct utility triggers
    if clean_text.startswith("/"):
        return QueryRoute.COMMAND

    # 2. BEHAVIOR_UPDATE detection
    if _INSTRUCTION_PREFIX_RE.match(clean_text):
        return QueryRoute.BEHAVIOR_UPDATE

    # 3. INTROSPECTION detection — must run before PREFERENCE_QUERY.
    # Catches questions about the system's own curiosity, goals, and interests.
    if _INTROSPECTION_RE.search(clean_text):
        return QueryRoute.INTROSPECTION

    # 3b. PREFERENCE_QUERY detection.
    # "what do you think" only counts when it IS the whole input (not a trailing filler).
    if _PREFERENCE_QUERY_RE.search(clean_text) or _WHAT_DO_YOU_THINK_RE.match(clean_text):
        return QueryRoute.PREFERENCE_QUERY

    # 4. KNOWLEDGE_OFFER detection
    if _KNOWLEDGE_OFFER_RE.search(clean_text) or _KNOWLEDGE_OFFER_SHORT_RE.match(clean_text):
        return QueryRoute.KNOWLEDGE_OFFER

    # 4b. TASK_EXECUTION detection — imperative action verbs that should run a procedure card.
    # Only fires when the sentence is NOT a question (no trailing ? and no leading interrogative).
    _is_task_candidate = bool(_TASK_EXECUTION_RE.match(clean_text))
    _is_bare_question = clean_text.endswith("?") or bool(re.match(
        r'^\s*(?:who|what|where|when|why|how|which|does|do|did|is|are|was|were|can|could|will|would|should)\b',
        clean_text, re.I,
    ))
    if _is_task_candidate and not _is_bare_question:
        return QueryRoute.TASK_EXECUTION

    # 4d. QUESTION fast-path
    # A sentence is a question only when:
    #   • It ends with ?
    #   • An interrogative word appears at the START (not mid-sentence relative clauses
    #     like "a person who codes" or "a vibe coder is someone that writes")
    #   • It matches the aux-verb pattern at the start ("do you", "can you", etc.)
    # "who"/"what" mid-sentence (relative clauses) must NOT trigger question routing.
    _ends_question = clean_text.endswith("?")
    _starts_question = bool(re.match(
        r'^\s*(?:who|what|where|when|why|how|which|whose|whom|does|do|did|is|are|was|were|can|could|will|would|should|shall|may|might|must|have|has|had)\b',
        clean_text, re.I
    ))
    _is_question   = _ends_question or _starts_question
    _self_directed = bool(re.search(r'\byou\b|\byour\b', clean_text, re.I))
    if _is_question and not _self_directed:
        return QueryRoute.QUESTION

    # 5. SELF_TEACH (Explicit assistant updates, e.g. "your name is...", "Travis created you")
    if _SELF_TEACH_EXPLICIT_RE.search(clean_text):
        return QueryRoute.SELF_TEACH

    # 6. USER_UPDATE detection ("my name is...", "I live in...")
    if _USER_INTRO_MY_RE.search(clean_text) or _USER_INTRO_IM_RE.search(clean_text) or _USER_MODEL_RE.match(clean_text):
        return QueryRoute.USER_UPDATE

    # 7. KNOWLEDGE (Explicit teaching: starts with "learn that...", etc.)
    if _EXPLICIT_TEACH_RE.search(clean_text):
        return QueryRoute.KNOWLEDGE

    # 7b. CONVERSATIONAL_CONTEXT detection
    if _CONVERSATIONAL_CONTEXT_RE.search(clean_text):
        return QueryRoute.CONVERSATIONAL_CONTEXT

    # 8. SOCIAL detection (Greetings, wellbeing queries, compliments, social plans)
    if _COMPLIMENT_RE.search(clean_text):
        return QueryRoute.SOCIAL
    if _SOCIAL_PLAN_RE.search(clean_text) or _CONVERSATION_ACT_RE.search(clean_text):
        return QueryRoute.SOCIAL
    if social_detector:
        res = social_detector.detect(clean_text)
        if res.is_social:
            # Check if it was specifically a name introduction
            if "introduction" in [t.value for t in res.types]:
                return QueryRoute.USER_UPDATE
            return QueryRoute.SOCIAL

    # 9. SELF check for identity query (who are you, tell me about yourself)
    if identity_resolver and identity_resolver.references_self(clean_text):
        if identity_resolver.is_self_query(clean_text):
            return QueryRoute.SELF_QUERY
        if identity_resolver.is_self_teaching(clean_text):
            return QueryRoute.SELF_TEACH

    # 9b. Remaining self-directed questions that didn't match SELF_QUERY
    #     (e.g. "who created you?" when no identity_resolver is available)
    if _is_question:
        return QueryRoute.QUESTION

    # 11. KNOWLEDGE — try NLP parser first (catches "humans come from earth" etc.)
    from .nlp_parser import can_convert_to_graph as _can_parse
    if _can_parse(clean_text):
        return QueryRoute.KNOWLEDGE

    # 11b. Legacy fallback: regex pattern match
    from .learning_engine import RELATIONSHIP_PATTERNS
    for pattern, _ in RELATIONSHIP_PATTERNS:
        if pattern.search(clean_text):
            return QueryRoute.KNOWLEDGE

    return QueryRoute.GRAPH_QUERY


def resolve_pronouns(text: str, user_name: str, active_nodes: list[str], active_entities: list[str] = None) -> str:
    """
    Resolve first-person pronouns (I, my, me) to the user's name,
    and third-person pronouns (he, him, his, she, her, it) to the active context node.
    """
    cleaned = text
    target_node = None
    if active_entities:
        target_node = active_entities[0]
    elif active_nodes:
        target_node = active_nodes[0]
    else:
        # Scan text for capitalized words (skip common non-entity words)
        _skip = {"I", "Yes", "No", "Hello", "Hi", "The", "A", "An", "This", "That"}
        candidates = re.findall(r'\b[A-Z][a-z]+\b', text)
        for c in candidates:
            if c not in _skip:
                target_node = c
                break

    # Resolve first-person pronouns
    cleaned = re.sub(r'\b[iI]\b', user_name, cleaned)
    cleaned = re.sub(r"\b[iI]\'m\b", f"{user_name} is", cleaned)
    cleaned = re.sub(r'\bmy\b', f"{user_name}'s", cleaned)
    cleaned = re.sub(r'\bme\b', user_name, cleaned)

    # Resolve third-person pronouns (only when a context node is known)
    if target_node:
        cleaned = re.sub(r'\b(?:he|she|it)\b', target_node, cleaned)
        cleaned = re.sub(r"\b(?:he|she|it)\'s\b", f"{target_node} is", cleaned)
        cleaned = re.sub(r'\b(?:him|her)\b', target_node, cleaned)
        cleaned = re.sub(r'\b(?:his|its)\b', f"{target_node}'s", cleaned)

    # Grammatical adjustments
    cleaned = re.sub(r'\b' + re.escape(user_name) + r'\s+currently\s+live\b', f"{user_name} currently lives", cleaned, flags=re.I)
    cleaned = re.sub(r'\b' + re.escape(user_name) + r'\s+live\b', f"{user_name} lives", cleaned, flags=re.I)
    cleaned = re.sub(r'\b' + re.escape(user_name) + r'\s+enjoys?\b', f"{user_name} enjoys", cleaned, flags=re.I)
    cleaned = re.sub(r'\b' + re.escape(user_name) + r'\s+likes?\b', f"{user_name} likes", cleaned, flags=re.I)

    return cleaned


def classify_statement_category(text: str, user_name: str = "User") -> StatementCategory:
    """
    Categorize text into StatementCategory.
    """
    lower = text.lower()
    
    # 1. SOCIAL_STATEMENT
    if _CONVERSATION_ACT_RE.search(text) or any(w in lower for w in ("hello", "hi", "thanks", "thank you", "goodbye")):
        return StatementCategory.SOCIAL_STATEMENT

    # 2. EMOTIONAL_STATEMENT
    emotional_words = {"happy", "sad", "angry", "hurt", "hurting", "excited", "scared", "afraid", "worried", "anxious", "depressed"}
    if any(word in lower for word in emotional_words):
        return StatementCategory.EMOTIONAL_STATEMENT

    # 3. PERSONAL_PREFERENCE
    preference_verbs = {"enjoy", "enjoys", "like", "likes", "love", "loves", "prefer", "prefers", "hate", "hates"}
    if any(f" {verb} " in f" {lower} " for verb in preference_verbs):
        return StatementCategory.PERSONAL_PREFERENCE

    # 4. PERSONAL_OBSERVATION
    observation_adjectives = {"sweet", "loving", "cute", "friendly", "mean", "playful", "wild", "loud", "quiet"}
    if any(word in lower for word in observation_adjectives):
        return StatementCategory.PERSONAL_OBSERVATION

    # 5. OBJECTIVE_FACT
    return StatementCategory.OBJECTIVE_FACT


def determine_conversation_mode(
    text: str,
    query_route: QueryRoute,
) -> ConversationMode:
    """
    Determine the active conversation mode based on user intent and query route.
    """
    clean = text.strip().lower()

    # 1. CASUAL_CHAT
    if any(phrase in clean for phrase in (
        "let's just chat", "let's chat", "just chat", "just chatting", "let's talk",
        "how was your day", "how is your day", "how's your day", "what's on your mind",
        "tell me a story", "talk to me"
    )):
        return ConversationMode.CASUAL_CHAT

    # 2. TROUBLESHOOTING
    if any(phrase in clean for phrase in (
        "actually", "correction", "wrong", "incorrect", "fix ", "modify ", "update "
    )) or query_route == QueryRoute.BEHAVIOR_UPDATE:
        return ConversationMode.TROUBLESHOOTING

    # 3. LEARNING
    if any(phrase in clean for phrase in (
        "teach me", "tell me about", "explain", "how do i", "how can i", "show me"
    )):
        return ConversationMode.LEARNING

    # 4. KNOWLEDGE_CAPTURE
    if query_route in (QueryRoute.KNOWLEDGE, QueryRoute.SELF_TEACH, QueryRoute.USER_UPDATE):
        return ConversationMode.KNOWLEDGE_CAPTURE

    # 4b. TASK_EXECUTION
    if query_route == QueryRoute.TASK_EXECUTION:
        return ConversationMode.TROUBLESHOOTING

    # 5. QUESTION_ANSWERING
    if query_route in (QueryRoute.QUESTION, QueryRoute.SELF_QUERY, QueryRoute.GRAPH_QUERY, QueryRoute.PREFERENCE_QUERY):
        return ConversationMode.QUESTION_ANSWERING

    # 6. SOCIAL_CONVERSATION
    if query_route == QueryRoute.SOCIAL:
        return ConversationMode.SOCIAL_CONVERSATION

    return ConversationMode.CASUAL_CHAT

