#!/usr/bin/env python3
"""
Cognitive Architecture — interactive CLI.

Commands:
  :debug          toggle debug mode (shows full evidence packets)
  :stats          knowledge graph statistics
  :consolidate    run consolidation pass
  :reload         reload vault from disk
  :inspect <name> inspect a specific node
  :export         export evidence packet to JSON (last query)
  :engine claude  switch to Anthropic/Claude prediction engine
  :engine template switch to local template engine (no API required)
  :help           show help
  :quit / :exit   exit
"""
import sys
import json
from pathlib import Path

# Load .env before anything that reads environment variables
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

# Ensure the package is importable from this script's directory
sys.path.insert(0, str(Path(__file__).parent))

from src.orchestrator import Orchestrator
from src.prediction_engine import AnthropicPredictionEngine, TemplatePredictionEngine, OllamaPredictionEngine
from src.debug_interface import (
    console,
    display_trace,
    display_graph_stats,
    display_node_inspector,
    display_consolidation_report,
)

VAULT_PATH = str(Path(__file__).parent / "vault")

BANNER = """\
[bold cyan]
 +-----------------------------------------+
 |   Cognitive Architecture  v1.0          |
 |   Transparent Knowledge Graph System    |
 +-----------------------------------------+
[/bold cyan]"""

HELP_TEXT = """
[bold cyan]Query commands[/bold cyan]
  Type any question to query the knowledge graph.
  Type any statement to teach the system new knowledge.

[bold cyan]Teaching examples[/bold cyan]
  [dim]"Remember that Chance is a dog"[/dim]
  [dim]"Learn: dogs are mammals"[/dim]
  [dim]"Chance has brown fur"[/dim]
  [dim]"Actually, Chance is a golden retriever"[/dim]    (correction)

[bold cyan]System commands[/bold cyan]
  [yellow]:debug[/yellow]             Toggle debug mode (full evidence packet view)
  [yellow]:stats[/yellow]             Show graph statistics
  [yellow]:consolidate[/yellow]       Run knowledge consolidation pass
  [yellow]:reload[/yellow]            Reload vault from disk
  [yellow]:reset[/yellow]             Full reset — archive notes, wipe self-model + persona
  [yellow]:inspect <name>[/yellow]    Inspect a node by name
  [yellow]:export[/yellow]            Export last evidence packet to JSON
  [yellow]:engine claude[/yellow]     Use Anthropic/Claude prediction engine
  [yellow]:engine template[/yellow]   Use local template engine (no API key needed)
  [yellow]:engine ollama[/yellow]     Use local Ollama engine (default model: llama3.2)
  [yellow]:engine ollama <model>[/yellow] Use a specific Ollama model (e.g. mistral, phi3)
  [yellow]:help[/yellow]              Show this help
  [yellow]:quit[/yellow]              Exit
"""


def main():
    console.print(BANNER)

    # Initialize orchestrator
    try:
        console.print("[dim]Loading knowledge graph from vault...[/dim]")
        orchestrator = Orchestrator(VAULT_PATH)
        stats = orchestrator.get_graph_stats()
        console.print(
            f"[green]✓[/green] Loaded [bold]{stats['total_nodes']}[/bold] nodes, "
            f"[bold]{stats['total_edges']}[/bold] edges  "
            f"([dim]vault: {VAULT_PATH}[/dim])"
        )
    except Exception as exc:
        console.print(f"[red]Initialization failed: {exc}[/red]")
        raise

    debug_mode = False
    last_trace = None

    console.print(
        f"\n[dim]Engine: {orchestrator.prediction_engine.name()} | "
        f"Debug: {'ON' if debug_mode else 'OFF'} | "
        f"Type :help for commands[/dim]\n"
    )

    while True:
        try:
            user_input = Prompt.ask("[bold blue]You[/bold blue]")
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        text = user_input.strip()
        if not text:
            continue

        # ----------------------------------------------------------------
        # Commands
        # ----------------------------------------------------------------
        if text.startswith(":"):
            cmd_raw = text[1:].strip()
            cmd = cmd_raw.lower()

            if cmd in ("quit", "exit", "q"):
                console.print("[dim]Goodbye.[/dim]")
                break

            elif cmd == "debug":
                debug_mode = not debug_mode
                console.print(f"[yellow]Debug mode: {'ON' if debug_mode else 'OFF'}[/yellow]")

            elif cmd == "stats":
                display_graph_stats(orchestrator.get_graph_stats())

            elif cmd == "consolidate":
                console.print("[dim]Running consolidation…[/dim]")
                report = orchestrator.consolidate()
                display_consolidation_report(report)

            elif cmd == "reload":
                orchestrator.reload_graph()
                orchestrator.retrieval_engine.rebuild_index()
                s = orchestrator.get_graph_stats()
                console.print(
                    f"[green]Reloaded: {s['total_nodes']} nodes, {s['total_edges']} edges[/green]"
                )

            elif cmd == "reset":
                import shutil
                from src.self_model import SelfModel, IdentityResolver
                from src.persona import PersonaEvolver

                vault_path = Path(VAULT_PATH)
                trash_dir  = vault_path / "meta" / "trash"
                trash_dir.mkdir(parents=True, exist_ok=True)
                meta_dir   = vault_path / "meta"

                # Archive .md files
                moved = 0
                for md_file in vault_path.rglob("*.md"):
                    if "trash" in md_file.parts:
                        continue
                    dest = trash_dir / md_file.name
                    if dest.exists():
                        dest = trash_dir / f"{md_file.stem}_{md_file.stat().st_mtime_ns}{md_file.suffix}"
                    shutil.move(str(md_file), str(dest))
                    moved += 1

                # Delete meta state files
                for meta_file in ("self_model.json", "persona.json"):
                    p = meta_dir / meta_file
                    if p.exists():
                        p.unlink()

                # Wipe graph
                orchestrator.graph.load([], [])
                orchestrator.retrieval_engine.rebuild_index()

                # Reinitialise self-model and persona in-process
                orchestrator.self_model = SelfModel(meta_dir / "self_model.json")
                orchestrator.identity_resolver = IdentityResolver(orchestrator.self_model)
                orchestrator.evolver = PersonaEvolver.load(meta_dir / "persona.json")
                orchestrator.prediction_engine.persona = orchestrator.evolver.profile

                console.print(
                    f"[green]Reset complete.[/green] "
                    f"{moved} note(s) archived to trash. "
                    "Self-model and persona restored to defaults."
                )

            elif cmd.startswith("inspect "):
                name = cmd_raw[8:].strip()
                nodes = orchestrator.graph.get_node_by_name(name)
                if not nodes:
                    # Fuzzy: search for anything containing the name
                    nodes = [
                        n for n in orchestrator.graph.get_all_nodes()
                        if name.lower() in n.name.lower()
                    ]
                if not nodes:
                    console.print(f"[red]No node found matching '{name}'[/red]")
                else:
                    for node in nodes:
                        display_node_inspector(node, orchestrator.graph)

            elif cmd == "export":
                if last_trace is None:
                    console.print("[yellow]No query has been run yet.[/yellow]")
                else:
                    out_path = Path(__file__).parent / "last_evidence.json"
                    data = last_trace.evidence_packet.to_debug_dict()
                    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
                    console.print(f"[green]Evidence packet exported to {out_path}[/green]")

            elif cmd == "engine claude":
                orchestrator.prediction_engine = AnthropicPredictionEngine()
                console.print(f"[yellow]Switched to {orchestrator.prediction_engine.name()}[/yellow]")

            elif cmd == "engine template":
                orchestrator.prediction_engine = TemplatePredictionEngine()
                console.print(f"[yellow]Switched to {orchestrator.prediction_engine.name()}[/yellow]")

            elif cmd.startswith("engine ollama"):
                model = cmd_raw[13:].strip() or None   # ":engine ollama mistral" → "mistral"
                orchestrator.prediction_engine = OllamaPredictionEngine(model=model)
                console.print(f"[yellow]Switched to {orchestrator.prediction_engine.name()}[/yellow]")

            elif cmd == "help":
                console.print(HELP_TEXT)

            else:
                console.print(f"[red]Unknown command: :{cmd_raw}[/red]  (type :help)")
            continue

        # ----------------------------------------------------------------
        # Process query / teaching
        # ----------------------------------------------------------------
        try:
            trace = orchestrator.process(text)
            last_trace = trace

            if debug_mode:
                display_trace(trace, verbose=True)
            else:
                console.print(Panel(
                    trace.response,
                    title="[bold green]Response[/bold green]",
                    border_style="green",
                    padding=(0, 1),
                ))
                # Brief source attribution line
                ev = trace.evidence_packet
                if ev.retrieved_notes:
                    top_sources = [r.node.name for r in ev.retrieved_notes[:5]]
                    console.print(
                        f"[dim]Sources: {', '.join(top_sources)} | "
                        f"{len(ev.retrieved_notes)} nodes | "
                        f"{len(ev.traversal_steps)} traversal steps | "
                        f"{trace.processing_time_ms:.0f} ms[/dim]"
                    )
                elif trace.learning_result:
                    console.print(f"[dim]{trace.response}[/dim]")

        except Exception as exc:
            console.print(f"[red]Error: {exc}[/red]")
            if debug_mode:
                import traceback
                console.print(traceback.format_exc())


if __name__ == "__main__":
    main()
