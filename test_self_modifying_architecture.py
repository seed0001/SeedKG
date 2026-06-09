import shutil
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path("c:/Users/travi/Downloads/cognitive_architecture/cognitive_architecture/cognitive_architecture").resolve()))

from src.orchestrator import Orchestrator

def main():
    test_vault = Path("temp_vault_test_self_modifying")
    if test_vault.exists():
        shutil.rmtree(test_vault)
    test_vault.mkdir(parents=True, exist_ok=True)
    
    try:
        print("Initializing Orchestrator for self-modifying architecture tests...")
        orch = Orchestrator(str(test_vault))
        
        # 1. Test Concept Discovery
        print("\n--- 1. Testing Concept Discovery ---")
        orch.process("Dog has fur")
        orch.process("Cat has fur")
        orch.process("Rabbit has fur")
        
        # Ingest "Dog is a pet" to ensure animal category discovery heuristic works
        orch.process("Dog is a pet")
        
        print("Running consolidation...")
        report = orch.consolidate()
        print(f"Consolidation report finding: {report.get('concepts_discovered', [])}")
        
        all_nodes = [n.name for n in orch.graph.get_all_nodes()]
        print(f"Graph nodes after consolidation: {all_nodes}")
        
        assert "fur-bearing animal" in all_nodes, "Expected 'fur-bearing animal' concept to be discovered"
        
        # Verify the dog/cat/rabbit is_a fur-bearing animal edges
        dog_nodes = orch.graph.get_node_by_name("Dog")
        assert len(dog_nodes) > 0
        dog_edges = orch.graph.get_outbound_edges(dog_nodes[0].id)
        has_is_a_fur = False
        for target_id, edata in dog_edges:
            tgt_node = orch.graph.get_node(target_id)
            if tgt_node and tgt_node.name == "fur-bearing animal" and edata.get("relation_type") == "is_a":
                has_is_a_fur = True
                break
        assert has_is_a_fur, "Expected Dog to have is_a edge to fur-bearing animal"
        
        # 2. Test Belief Competition & Evidence Histories
        print("\n--- 2. Testing Belief Competition ---")
        orch.process("Chance is a labrador")
        orch.process("Chance is a pitbull")
        orch.process("Chance is a pitbull!")
        
        # Ingest "Chance is a dog" so it inherits pet/animal type to trigger goal gap detections if any
        orch.process("Chance is a dog")
        
        # Get edges for Chance to verify confidences
        chance_nodes = orch.graph.get_node_by_name("Chance")
        assert len(chance_nodes) > 0
        chance_id = chance_nodes[0].id
        
        out_edges = orch.graph.get_outbound_edges(chance_id)
        labrador_conf = 0.0
        pitbull_conf = 0.0
        for tid, edata in out_edges:
            tgt_node = orch.graph.get_node(tid)
            if tgt_node:
                if tgt_node.name == "labrador":
                    labrador_conf = edata.get("confidence", 0.0)
                elif tgt_node.name == "pitbull":
                    pitbull_conf = edata.get("confidence", 0.0)
                    
        print(f"Chance is labrador confidence: {labrador_conf:.2%}")
        print(f"Chance is pitbull confidence: {pitbull_conf:.2%}")
        assert pitbull_conf > labrador_conf, "Pitbull confidence should be higher than Labrador confidence due to evidence history weight"
        
        # Query Chance's breed
        trace = orch.process("Is Chance a pitbull?")
        print(f"DEBUG - Supporting Context:\n{trace.evidence_packet.supporting_context}\n")
        print(f"Response: {trace.response}")
        assert "currently favor" in trace.response and "pitbull" in trace.response, "Response should explain favored belief option"
        assert "outweigh" in trace.response, "Response should mention that evidence outweighs other option"

        
        # 3. Test Goal Generation & Active curiosity queries
        print("\n--- 3. Testing Goal Generation & Active Curiosity Queries ---")
        # Check active goals
        active_goals = [g.description for g in orch.goal_engine.get_active_goals()]
        print(f"Active goals: {active_goals}")
        assert any("conflict" in g for g in active_goals), "Expected conflict resolution goal to be generated"
        assert any("fur-bearing animal" in g for g in active_goals), "Expected concept abstraction goal to be generated"
        
        # Query goals
        goal_trace = orch.process("What are your goals?")
        print(f"Response to 'What are your goals?':\n{goal_trace.response}")
        assert "conflict" in goal_trace.response or "goals" in goal_trace.response.lower(), "Goal query should list active goals"
        
        # Query about Chance under partial confidence
        trace_curiosity = orch.process("Tell me about Chance.")
        print(f"Response under partial confidence:\n{trace_curiosity.response}")
        assert "active investigation" in trace_curiosity.response, "Expected proactive curiosity note about active investigation"
        assert "conflict" in trace_curiosity.response or "clarify" in trace_curiosity.response, "Expected clarification prompt"
        
        print("\nAll self-modifying cognitive architecture tests passed successfully!")
        
    finally:
        if test_vault.exists():
            shutil.rmtree(test_vault)

if __name__ == "__main__":
    main()
