import shutil
import sys
import time
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path("c:/Users/travi/Downloads/cognitive_architecture/cognitive_architecture/cognitive_architecture").resolve()))

from src.orchestrator import Orchestrator

def main():
    test_vault = Path("temp_vault_test_decomp")
    if test_vault.exists():
        shutil.rmtree(test_vault)
    test_vault.mkdir(parents=True, exist_ok=True)
    
    try:
        print("Initializing Orchestrator for query decomposition tests...")
        orch = Orchestrator(str(test_vault))
        
        # 1. Teach facts to graph
        print("\n--- Ingesting knowledge ---")
        orch.process("Travis lives in Seattle")
        orch.process("Travis owns Chance")
        orch.process("Chance is a dog")
        
        # Verify graph contains expected entities
        all_nodes = [n.name for n in orch.graph.get_all_nodes()]
        print(f"Graph nodes: {all_nodes}")
        
        # 2. Test decomposed query splitting and retrieval
        print("\n--- Testing Decomposed Query Split & Retrieve ---")
        # Ask: "Who owns Chance and where does Travis live?"
        trace = orch.process("Who owns Chance and where does Travis live?")
        print(f"Query: 'Who owns Chance and where does Travis live?'")
        print(f"Response:\n{trace.response}")
        print(f"Query Route: {trace.query_route}")
        
        # Assertions
        assert "decomposed_query" in trace.query_route or "post_action_continuation" in trace.query_route, \
            f"Expected decomposed query routing, got: {trace.query_route}"
        assert "owns Chance" in trace.response or "Travis owns Chance" in trace.response, \
            "Response should contain ownership information about Chance"
        assert "Seattle" in trace.response or "lives in Seattle" in trace.response, \
            "Response should contain location information about Travis"
            
        # 3. Test relationship path retrieval between query topics
        print("\n--- Testing Relationship Path Retrieval ---")
        trace_rel = orch.process("What is the relation between Travis and Chance?")
        print(f"Query: 'What is the relation between Travis and Chance?'")
        print(f"Response:\n{trace_rel.response}")
        print(f"Retrieved notes: {[n.node.name for n in trace_rel.evidence_packet.retrieved_notes]}")
        
        # Travis and Chance should both be retrieved, and their relation should be in the response
        retrieved_names = [n.node.name for n in trace_rel.evidence_packet.retrieved_notes]
        assert "Travis" in retrieved_names, "Travis should be in retrieved nodes"
        assert "Chance" in retrieved_names, "Chance should be in retrieved nodes"
        assert "owns" in trace_rel.response or "owns Chance" in trace_rel.response or "owns Chance" in trace_rel.response, \
            "Response should describe relationship between Travis and Chance"

        print("\nAll query planner and multi-entity extraction tests passed successfully!")
        
    finally:
        if test_vault.exists():
            shutil.rmtree(test_vault)

if __name__ == "__main__":
    main()
