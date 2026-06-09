import sys
from pathlib import Path

# Insert codebase path directly
sys.path.insert(0, "c:/Users/travi/Downloads/cognitive_architecture/cognitive_architecture")

from src.orchestrator import Orchestrator
from src.prediction_engine import TemplatePredictionEngine
from src.nlp_parser import parse_multi_sentence

def run_tests():
    vault_path = "c:/Users/travi/Downloads/cognitive_architecture/cognitive_architecture/vault"
    orchestrator = Orchestrator(vault_path, prediction_engine=TemplatePredictionEngine())
    
    # 1. Test verb parsing
    print("Testing present-perfect verb parsing...")
    text = "The apprenticeship program has already produced three full-time employees"
    triples = parse_multi_sentence(text)
    print("Triples extracted:")
    for t in triples:
        print(f"  {t}")
    # Assertions
    assert len(triples) == 1
    assert triples[0].predicate == "creates"
    assert triples[0].object == "three full-time employees"
    print("-> Verb parsing PASSED")
    
    # 2. Test name-match ranking accumulation
    print("\nTesting retrieval ranking with multiple query tokens...")
    # Dynamically inject nodes to test ranking
    from src.models import KnowledgeNode, NodeType
    node1 = KnowledgeNode(id="n1", name="Other business owners", node_type=NodeType.CONCEPT, content="They assumed sales would decline.")
    node2 = KnowledgeNode(id="n2", name="Cheaper alternatives", node_type=NodeType.CONCEPT, content="Customers supported despite cheaper alternatives.")
    orchestrator.graph.add_node(node1)
    orchestrator.graph.add_node(node2)
    orchestrator.retrieval_engine.rebuild_index()

    results = orchestrator.retrieval_engine.retrieve("What assumptions did other business owners make?")
    print("Retrieved nodes:")
    for r in results:
        print(f"  Node: {r.node.name}, Score: {r.score}, Reason: {r.retrieval_reason}")
    
    # Assertions: "Other business owners" should be at index 0 because it matches "other", "business", "owners" in name (accumulated score).
    assert results[0].node.name == "Other business owners"
    print("-> Retrieval ranking PASSED")

    # 3. Test prompt name normalization
    print("\nTesting prompt name normalization...")
    from src.models import KnowledgeNode, RetrievedNote, EvidencePacket
    mock_node = KnowledgeNode(
        id="test_id",
        name="already produced three full-time employees_1",
        node_type=NodeType.ENTITY,
        content="# already produced three full-time employees_1\nSome content here.",
        tags=[]
    )
    ev = EvidencePacket(
        query="test",
        query_concepts=[],
        seed_nodes=[],
        retrieved_notes=[RetrievedNote(node=mock_node, score=1.0, retrieval_reason="test", retrieval_method="test")],
        traversal_steps=[],
        inference_chain=[],
        confidence_scores={},
        supporting_context="",
        evidence_confidence=1.0,
        confidence_mode="high_confidence"
    )
    prompt_user_msg = orchestrator.prediction_engine._format_user_message(ev)
    print("Prompt formatted user message:\n", prompt_user_msg)
    assert "already produced three full-time employees_1" not in prompt_user_msg
    assert "already produced three full-time employees" in prompt_user_msg
    print("-> Name normalization PASSED")
    
    print("\nAll quality verification tests passed successfully!")

if __name__ == "__main__":
    run_tests()
