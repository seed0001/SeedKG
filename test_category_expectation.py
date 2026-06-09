import shutil
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path("c:/Users/travi/Downloads/cognitive_architecture/cognitive_architecture/cognitive_architecture").resolve()))

from src.orchestrator import Orchestrator

def main():
    test_vault = Path("temp_vault_test_expectation")
    if test_vault.exists():
        shutil.rmtree(test_vault)
    test_vault.mkdir(parents=True, exist_ok=True)
    
    try:
        print("Initializing Orchestrator for expectation tests...")
        orch = Orchestrator(str(test_vault))
        
        # 1. Ingest Connor's age with different syntaxes to test normalization
        print("\n--- 1. Testing Age Normalization ---")
        orch.process("Connor is 19")
        
        all_nodes = [n.name for n in orch.graph.get_all_nodes()]
        print(f"Graph nodes after Connor is 19: {all_nodes}")
        
        # Ensure it normalized "19" to "19_year_old"
        assert "19_year_old" in all_nodes, "Expected '19_year_old' node to be created"
        assert "19" not in all_nodes, "Did not expect literal '19' node to be created"
        
        # Verify the edge
        connor_nodes = orch.graph.get_node_by_name("Connor")
        assert len(connor_nodes) > 0, "Connor node should exist"
        connor_id = connor_nodes[0].id
        out_edges = orch.graph.get_outbound_edges(connor_id)
        print(f"Connor outbound edges: {[(target, edata.get('relation_type')) for target, edata in out_edges]}")
        
        is_a_19 = False
        for target_id, edata in out_edges:
            target_node = orch.graph.get_node(target_id)
            if target_node and target_node.name == "19_year_old" and edata.get("relation_type") in ("is_a", "instance_of"):
                is_a_19 = True
                break
        assert is_a_19, "Expected Connor to have an is_a/instance_of edge to 19_year_old"

        # 2. Ingest 19-year-old expectations/attributes
        print("\n--- 2. Ingesting 19-year-old Attributes ---")
        orch.process("19-year-old's attribute is self-discovery")
        orch.process("19-year-old's attribute is independence")
        orch.process("19-year-old's attribute is future-planning")
        
        print("Graph nodes after ingesting attributes:")
        print([n.name for n in orch.graph.get_all_nodes()])
        
        # 3. Query expectations
        print("\n--- 3. Testing Category Expectation Rule & Synthesis ---")
        trace = orch.process("What can Connor expect?")
        print(f"Query: 'What can Connor expect?' -> Response:\n{trace.response}")
        
        print("\n--- DIAGNOSTICS ---")
        print(f"Retrieved notes: {[r.node.name for r in trace.evidence_packet.retrieved_notes]}")
        print(f"Traversal steps: {[(s.from_node_name, s.to_node_name, s.relation_type) for s in trace.evidence_packet.traversal_steps]}")
        # Clean unicode characters before printing to avoid Windows console errors
        clean_chain = [s.replace(" → ", " -> ").encode("ascii", errors="replace").decode("ascii") for s in trace.evidence_packet.inference_chain]
        clean_context = trace.evidence_packet.supporting_context.replace(" → ", " -> ").encode("ascii", errors="replace").decode("ascii")
        print(f"Inference chain: {clean_chain}")
        print(f"Supporting context:\n{clean_context}")
        
        # Assertions on synthesized response
        assert "self-discovery" in trace.response.lower(), "Expected self-discovery in response"
        assert "independence" in trace.response.lower(), "Expected independence in response"
        assert "future-planning" in trace.response.lower(), "Expected future-planning in response"
        assert "connor" in trace.response.lower() and "can expect" in trace.response.lower(), "Expected correct expectation prefix"
        
        # Verify reasoning path
        assert "Reasoning Path" in trace.response, "Expected 'Reasoning Path' trace in response"
        assert "category_expectation" in trace.response or "Conclusion" in trace.response, \
            "Expected correct rule trace in reasoning path conclusion"
            
        print("\nAll expectation and age normalization tests passed successfully!")
        
    finally:
        if test_vault.exists():
            shutil.rmtree(test_vault)

if __name__ == "__main__":
    main()
