---
id: "proc-summarize-knowledge-001"
name: "summarize-knowledge"
type: "procedure"
confidence: 1.0
tags: [summarize, knowledge, graph, report]
source: "system"
created: "2026-06-08T00:00:00"
modified: "2026-06-08T00:00:00"
triggers:
  - "summarize knowledge"
  - "summarize what you know"
  - "generate knowledge summary"
  - "create a knowledge report"
  - "summarize the graph"
inputs:
  - name: topic
    type: string
    required: false
    default: ""
steps:
  - id: s1
    action: graph_query
    query: "{topic}"
    output: graph_results
  - id: s2
    action: llm_compose
    prompt: "Summarize the following knowledge graph nodes into a concise, readable report:\n\n{graph_results}"
    output: summary
  - id: s3
    action: notify
    message: "Knowledge summary generated for topic: {topic}"
relationships: []
history:
  - timestamp: "2026-06-08T00:00:00"
    action: "created"
    source: "system"
---

# summarize-knowledge

Queries the knowledge graph for relevant nodes and composes a readable summary using the active prediction engine.
