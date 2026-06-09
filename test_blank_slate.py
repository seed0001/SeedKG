import sys
import shutil
import time
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path("c:/Users/travi/Downloads/cognitive_architecture/cognitive_architecture/cognitive_architecture").resolve()))

from src.orchestrator import Orchestrator

def main():
    # 1. Setup temporary vault directory for a clean blank slate
    test_vault = Path("c:/Users/travi/Downloads/cognitive_architecture/cognitive_architecture/cognitive_architecture/temp_vault_test")
    if test_vault.exists():
        shutil.rmtree(test_vault)
    test_vault.mkdir(parents=True, exist_ok=True)
    
    try:
        print("Initializing Orchestrator with a clean test vault...")
        orch = Orchestrator(str(test_vault))
        
        # Verify blank slate
        print("\n--- Testing Blank Slate Defaults ---")
        self_snap = orch.self_model.snapshot()
        print(f"Self-model attributes snapshot: {self_snap}")
        assert len(self_snap) == 0, f"Expected 0 default self-model properties, got {len(self_snap)}"
        
        # Test "who are you" query under blank slate
        trace = orch.process("who are you")
        print(f"Query: 'who are you' -> Response: {trace.response!r}")
        assert "teach me" in trace.response.lower() or "your name is" in trace.response.lower(), \
            f"Response did not prompt name teaching: {trace.response}"
            
        # Test "what is your goal" under blank slate
        trace_goal = orch.process("what is your goal")
        print(f"Query: 'what is your goal' -> Response: {trace_goal.response!r}")
        assert "don't have a goal stored" in trace_goal.response.lower(), \
            f"Response was not expected goal gap message: {trace_goal.response}"

        # 2. Test teaching identity
        print("\n--- Testing Identity Teaching ---")
        trace_teach = orch.process("your name is Jarvis")
        print(f"Query: 'your name is Jarvis' -> Response: {trace_teach.response!r}")
        
        # Verify in-memory and graph update
        self_snap_updated = orch.self_model.snapshot()
        print(f"Updated self-model attributes: {self_snap_updated}")
        assert self_snap_updated.get("name") == "Jarvis", f"Expected name to be Jarvis, got {self_snap_updated.get('name')}"
        
        # Verify query route works after teaching name
        trace_identity = orch.process("who are you")
        print(f"Query: 'who are you' (post-teach) -> Response: {trace_identity.response!r}")
        assert "Jarvis" in trace_identity.response, f"Expected 'Jarvis' in response, got {trace_identity.response}"

        # 3. Test dynamic pet creation and generic curiosity resolutions
        print("\n--- Testing Generic Curiosity & Dynamic Resolution ---")
        # Ingest: "I have a dog, her name is Luna"
        trace_dog = orch.process("I have a dog, her name is Luna")
        print(f"Ingested: 'I have a dog, her name is Luna' -> Response: {trace_dog.response!r}")
        
        # Let's inspect the graph stats
        print(f"Graph nodes: {[n.name for n in orch.graph.get_all_nodes()]}")
        
        # Retrieve the gaps from the curiosity engine by running a question
        trace_luna = orch.process("tell me about Luna")
        print(f"Query: 'tell me about Luna' -> Response: {trace_luna.response!r}")
        
        # Retrieve active curiosity questions
        retrieved_notes = orch.retrieval_engine.retrieve(
            "Luna",
            top_k=5,
            active_nodes=orch.conversation_state.active_nodes
        )
        print(f"Retrieved notes: {[r.node.name for r in retrieved_notes]}")
        for r in retrieved_notes:
            out_edges = orch.graph.get_outbound_edges(r.node.id)
            print(f"Node '{r.node.name}' (id: '{r.node.id}') outbound edges: {[(target, edata.get('relation_type')) for target, edata in out_edges]}")
            in_edges = orch.graph.get_inbound_edges(r.node.id)
            print(f"Node '{r.node.name}' (id: '{r.node.id}') inbound edges: {[(src, edata.get('relation_type')) for src, edata in in_edges]}")

        gaps = orch.curiosity_engine.check_graph_gaps(orch.graph, retrieved_notes)
        print(f"Active curiosity gaps detected: {gaps}")
        assert any("Luna" in g for g in gaps), f"Expected Luna curiosity gaps, got {gaps}"
        
        # Now let's simulate the assistant asking one of the gaps and the user answering it
        # Assume last question was "How old is Luna?" and user replies "Luna is 3 years old"
        orch.conversation_state.history.append({"role": "assistant", "content": "How old is Luna?"})
        trace_age = orch.process("Luna is 3 years old")
        print(f"Ingested: 'Luna is 3 years old' -> Response: {trace_age.response!r}")
        
        # Verify age is resolved
        is_resolved = orch.curiosity_engine.is_resolved("Luna", "age")
        print(f"Is Luna age curiosity resolved: {is_resolved}")
        assert is_resolved, "Expected Luna's age curiosity gap to be resolved"
        
        print("\nAll blank slate and dynamic curiosity tests passed successfully!")
        
    finally:
        # Clean up temporary vault test directory
        if test_vault.exists():
            shutil.rmtree(test_vault)

if __name__ == "__main__":
    main()
