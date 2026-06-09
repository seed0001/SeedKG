"""
Developer debug interface.
Renders a full ProcessingTrace to the terminal using Rich so developers can
inspect every stage of the cognitive pipeline without opening any files.
"""
from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.tree import Tree
from rich.text import Text
from rich.columns import Columns
from rich import box

from .models import ProcessingTrace, EvidencePacket

console = Console()


# ------------------------------------------------------------------
# Top-level entry point
# ------------------------------------------------------------------

def display_trace(trace: ProcessingTrace, verbose: bool = True):
    console.rule(f"[bold cyan]Processing Trace  [{trace.processing_time_ms:.1f} ms]")
    console.print(f"[bold]Query:[/bold] {trace.query}")
    console.print(
        f"[dim]Engine: {trace.engine_name} | "
        f"Seed nodes: {len(trace.seed_note_names)} | "
        f"Expanded: {len(trace.expanded_note_names)}[/dim]"
    )
    console.print()

    if trace.learning_result:
        _display_learning_result(trace.learning_result)
    else:
        if trace.parsed_concepts:
            _display_concepts(trace.parsed_concepts)
        _display_evidence(trace.evidence_packet, verbose)

    _display_response(trace.response)
    console.print()


# ------------------------------------------------------------------
# Individual sections
# ------------------------------------------------------------------

def _display_concepts(concepts: list[str]):
    text = "  ".join(f"[cyan]{c}[/cyan]" for c in concepts[:20])
    console.print(Panel(text, title="[bold]Stage 1 — Extracted Concepts", border_style="blue"))
    console.print()


def _display_evidence(ev: EvidencePacket, verbose: bool):
    # Stage 2: Retrieved notes table
    if ev.retrieved_notes:
        table = Table(
            title="Stage 2 — Retrieved Knowledge (direct + expanded)",
            box=box.ROUNDED,
            show_lines=True,
            highlight=True,
        )
        table.add_column("Name", style="cyan bold", no_wrap=True)
        table.add_column("Type", style="magenta")
        table.add_column("Retrieval\nScore", justify="right", style="green")
        table.add_column("Node\nConf.", justify="right")
        table.add_column("Method", style="yellow")
        table.add_column("Hops", justify="center")
        table.add_column("Reason", style="dim", max_width=45)

        for r in ev.retrieved_notes:
            hops_str = "seed" if r.distance_from_seed == 0 else str(r.distance_from_seed)
            hop_style = "bold green" if r.distance_from_seed == 0 else "default"
            table.add_row(
                r.node.name,
                r.node.node_type.value,
                f"{r.score:.4f}",
                f"{r.node.confidence:.2f}",
                r.retrieval_method,
                f"[{hop_style}]{hops_str}[/{hop_style}]",
                r.retrieval_reason[:45] + ("…" if len(r.retrieval_reason) > 45 else ""),
            )
        console.print(table)
        console.print()

    # Stage 3: Traversal
    if ev.traversal_steps:
        tree = Tree("[bold yellow]Stage 3 — Graph Traversal Path")
        for step in ev.traversal_steps:
            arrow = "-->" if step.direction == "outbound" else "<--"
            tree.add(
                f"[cyan]{step.from_node_name}[/cyan]  "
                f"{arrow}[dim][{step.relation_type}][/dim]  "
                f"[green]{step.to_node_name}[/green]  "
                f"[dim](conf: {step.confidence:.2f})[/dim]"
            )
        console.print(Panel(tree, title="[bold]Stage 3 — Relationship Traversal", border_style="yellow"))
        console.print()

    # Stage 4: Inference chain
    if ev.inference_chain:
        chain_text = Text()
        for step in ev.inference_chain:
            if step.startswith("[Direct"):
                chain_text.append(f"  {step}\n", style="bold green")
            elif step.startswith("[Inheritance]"):
                chain_text.append(f"  {step}\n", style="bold yellow")
            elif step.startswith("[Graph traversal"):
                chain_text.append(f"  {step}\n", style="dim cyan")
            elif step.startswith("  '"):
                chain_text.append(f"  {step}\n", style="cyan")
            else:
                chain_text.append(f"  {step}\n", style="dim")
        console.print(Panel(
            chain_text,
            title="[bold]Stage 4 — Inference Chain (full audit trail)",
            border_style="green",
        ))
        console.print()

    # Confidence scores (optional verbose)
    if verbose and ev.confidence_scores:
        score_table = Table(title="Evidence Confidence Scores", box=box.SIMPLE)
        score_table.add_column("Node", style="cyan")
        score_table.add_column("Score", justify="right")
        score_table.add_column("Bar")
        for name, score in sorted(ev.confidence_scores.items(), key=lambda x: -x[1])[:12]:
            filled = int(score * 20)
            bar = "█" * filled + "░" * (20 - filled)
            score_table.add_row(name, f"{score:.4f}", f"[green]{bar}[/green]")
        console.print(score_table)
        console.print()


def _display_learning_result(result: dict):
    lines = []
    if result.get("subject"):
        lines.append(
            f"[bold]Parsed:[/bold] [cyan]{result['subject']}[/cyan] "
            f"--[yellow]{result['relation']}[/yellow]--> "
            f"[green]{result['object']}[/green]"
        )
    if result.get("nodes_created"):
        lines.append(f"[bold]Created nodes:[/bold] {', '.join(result['nodes_created'])}")
    if result.get("edges_created"):
        for e in result["edges_created"]:
            lines.append(f"  [green]+ {e}[/green]")
    if result.get("edges_updated"):
        for e in result["edges_updated"]:
            lines.append(f"  [yellow]~ {e}[/yellow]")
    if result.get("is_correction"):
        lines.append("[bold red]Correction applied[/bold red] (original data preserved in history)")
    if result.get("raw_memory"):
        lines.append("[dim]Stored as unstructured memory node[/dim]")

    console.print(Panel(
        "\n".join(lines) or "[dim]No structural changes[/dim]",
        title="[bold]Learning Engine — Knowledge Graph Update",
        border_style="cyan",
    ))
    console.print()


def _display_response(response: str):
    console.print(Panel(
        response,
        title="[bold green]Stage 5 — Response",
        border_style="green",
        padding=(1, 2),
    ))


# ------------------------------------------------------------------
# Standalone display helpers
# ------------------------------------------------------------------

def display_graph_stats(stats: dict):
    table = Table(title="Knowledge Graph Statistics", box=box.ROUNDED)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="green bold")
    table.add_row("Total nodes", str(stats.get("total_nodes", 0)))
    table.add_row("Total edges", str(stats.get("total_edges", 0)))
    table.add_row("Is DAG", "yes" if stats.get("is_dag") else "no")
    for ntype, count in stats.get("node_types", {}).items():
        table.add_row(f"  {ntype.capitalize()}", str(count))
    console.print(table)


def display_node_inspector(node, graph):
    from rich.markup import escape
    lines = [
        f"[bold]ID:[/bold]          {node.id}",
        f"[bold]Type:[/bold]        {node.node_type.value}",
        f"[bold]Confidence:[/bold]  {node.confidence:.4f}",
        f"[bold]Source:[/bold]      {node.source}",
        f"[bold]Created:[/bold]     {node.created_at[:19]}",
        f"[bold]Modified:[/bold]    {node.modified_at[:19]}",
        f"[bold]Tags:[/bold]        {', '.join(node.tags) or 'none'}",
        f"[bold]File:[/bold]        {node.file_path or 'not persisted'}",
    ]
    if node.history:
        lines.append(f"[bold]History:[/bold]     {len(node.history)} event(s)")

    console.print(Panel("\n".join(lines), title=f"[bold cyan]Node: {node.name}", border_style="cyan"))

    outbound = graph.get_outbound_edges(node.id)
    inbound = graph.get_inbound_edges(node.id)

    if outbound or inbound:
        rel_table = Table(box=box.SIMPLE, title="Relationships")
        rel_table.add_column("Direction")
        rel_table.add_column("Relation", style="yellow")
        rel_table.add_column("Node", style="cyan")
        rel_table.add_column("Confidence", justify="right")
        rel_table.add_column("Source", style="dim")
        for tid, edata in outbound:
            tn = graph.get_node(tid)
            if tn:
                rel_table.add_row(
                    "→ outbound", edata.get("relation_type", "?"),
                    tn.name, f"{edata.get('confidence', 1.0):.2f}",
                    edata.get("source", "?"),
                )
        for sid, edata in inbound:
            sn = graph.get_node(sid)
            if sn:
                rel_table.add_row(
                    "← inbound", edata.get("relation_type", "?"),
                    sn.name, f"{edata.get('confidence', 1.0):.2f}",
                    edata.get("source", "?"),
                )
        console.print(rel_table)

    if node.content.strip():
        console.print(Panel(
            escape(node.content.strip()[:600]),
            title="Content (first 600 chars)",
            border_style="dim",
        ))


def display_consolidation_report(report: dict):
    console.rule("[bold]Consolidation Report")
    console.print(f"[dim]Run at: {report.get('timestamp', '?')}[/dim]\n")

    stats = report.get("graph_stats", {})
    console.print(f"Graph: {stats.get('total_nodes', 0)} nodes, {stats.get('total_edges', 0)} edges\n")

    if report["duplicates_found"]:
        console.print(f"[bold yellow]Potential Duplicates ({len(report['duplicates_found'])}):[/bold yellow]")
        for d in report["duplicates_found"]:
            console.print(
                f"  • [cyan]{d['node1']}[/cyan] ≈ [cyan]{d['node2']}[/cyan] "
                f"(similarity: {d['similarity']:.1%})"
            )
    else:
        console.print("[green]No duplicate candidates found.[/green]")

    console.print()
    if report["contradictions_found"]:
        console.print(f"[bold red]Contradictions ({len(report['contradictions_found'])}):[/bold red]")
        for c in report["contradictions_found"]:
            console.print(f"  • [cyan]{c['node1']}[/cyan] contradicts [cyan]{c['node2']}[/cyan]")
    else:
        console.print("[green]No contradictions found.[/green]")

    console.print()
    if report["low_confidence_nodes"]:
        console.print(f"[bold dim]Low-Confidence Nodes ({len(report['low_confidence_nodes'])}):[/bold dim]")
        for n in report["low_confidence_nodes"]:
            console.print(f"  • {n['name']} (conf: {n['confidence']:.4f})")
    else:
        console.print("[green]No low-confidence nodes.[/green]")

    console.print()
    if report["abstractions_created"]:
        console.print(f"[bold green]Abstractions Created ({len(report['abstractions_created'])}):[/bold green]")
        for a in report["abstractions_created"]:
            console.print(f"  • [cyan]{a['name']}[/cyan] ← {', '.join(a['instances'])}")
    else:
        console.print("[dim]No new abstractions generated.[/dim]")

    wikilink_edges = report.get("untyped_wikilink_edges", 0)
    if wikilink_edges:
        console.print(f"\n[dim]Untyped wikilink edges in graph: {wikilink_edges}[/dim]")
