import shutil
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path("c:/Users/travi/Downloads/cognitive_architecture/cognitive_architecture/cognitive_architecture").resolve()))

from src.orchestrator import Orchestrator

def main():
    test_vault = Path("temp_vault_test_inference")
    if test_vault.exists():
        shutil.rmtree(test_vault)
    test_vault.mkdir(parents=True, exist_ok=True)
    
    try:
        print("Initializing Orchestrator for inference and reasoning tests...")
        orch = Orchestrator(str(test_vault))
        
        # 1. Stop learning questions as facts
        print("\n--- 1. Testing Question Safety Gate ---")
        q1 = "Does Travis have any dogs?"
        trace_q1 = orch.process(q1)
        print(f"Query: '{q1}'")
        print(f"Route: {trace_q1.query_route}")
        
        # Verify it was NOT learned in the graph
        all_nodes = [n.name for n in orch.graph.get_all_nodes()]
        print(f"Graph nodes after question: {all_nodes}")
        
        # A question should never create a node in the graph containing the question
        for node_name in all_nodes:
            assert "dogs" not in node_name.lower(), f"Question pollution detected in node: {node_name}"
            assert "travis" not in node_name.lower(), f"Question pollution detected in node: {node_name}"
            
        # 2. Ingest facts
        print("\n--- Ingesting Facts ---")
        orch.process("Travis owns Chance")
        orch.process("Chance is a dog")
        orch.process("Dog is a pet")
        orch.process("Travis is a vibe coder")
        
        print("Graph nodes after ingesting facts:")
        print([n.name for n in orch.graph.get_all_nodes()])
        
        # 3. Test relationship inheritance and confidence propagation
        print("\n--- 2 & 5. Testing Transitive Inference and Confidence Propagation ---")
        # Query for "Does Travis have any dogs?" should now trigger Yes/No logic
        trace_yn_dog = orch.process("Does Travis have any dogs?")
        print(f"Query: 'Does Travis have any dogs?' -> Response:\n{trace_yn_dog.response}")
        assert "yes" in trace_yn_dog.response.lower(), "Expected Yes response to dog ownership query"
        
        # Query for "Does Travis have any pets?"
        trace_yn_pet = orch.process("Does Travis have any pets?")
        print(f"Query: 'Does Travis have any pets?' -> Response:\n{trace_yn_pet.response}")
        assert "yes" in trace_yn_pet.response.lower(), "Expected Yes response to pet ownership query"
        
        # Verify confidence propagation is formatted in the reasoning path at the bottom
        # Let's inspect trace_yn_pet.response for confidence
        assert "Reasoning Path" in trace_yn_pet.response, "Expected 'Reasoning Path' trace in response"
        assert "Conclusion" in trace_yn_pet.response, "Expected 'Conclusion' in reasoning path"
        
        # 4. Question-type routing
        print("\n--- 3. Testing Question-Type Routing / Filtering ---")
        
        # What is Travis? -> Expected result: "Travis is a vibe coder" or details about Travis's identity
        trace_what_is = orch.process("What is Travis?")
        print(f"Query: 'What is Travis?' -> Response:\n{trace_what_is.response}")
        assert "vibe coder" in trace_what_is.response.lower(), "Expected identity fact 'vibe coder' in response"
        assert "chance" not in trace_what_is.response.lower() or "owns" not in trace_what_is.response.lower(), \
            "Expected ownership of Chance to be filtered out for identity query"
            
        # Who does Travis own? -> Expected result: "Chance" (ownership node)
        trace_owns = orch.process("Who does Travis own?")
        print(f"Query: 'Who does Travis own?' -> Response:\n{trace_owns.response}")
        assert "chance" in trace_owns.response.lower(), "Expected owned entity 'Chance' in response"
        assert "vibe coder" not in trace_owns.response.lower(), "Expected identity 'vibe coder' to be filtered out for ownership query"

        # What pets does Travis have? -> Expected result: "Chance"
        trace_pets = orch.process("What pets does Travis have?")
        print(f"Query: 'What pets does Travis have?' -> Response:\n{trace_pets.response}")
        assert "chance" in trace_pets.response.lower(), "Expected pet 'Chance' in response"
        assert "vibe coder" not in trace_pets.response.lower(), "Expected identity 'vibe coder' to be filtered out for pet query"
        
        print("\nAll inference, reasoning, and question routing tests passed successfully!")
        
    finally:
        if test_vault.exists():
            shutil.rmtree(test_vault)

if __name__ == "__main__":
    main()
