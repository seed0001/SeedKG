import sys
from pathlib import Path
sys.path.insert(0, str(Path("c:/Users/travi/Downloads/cognitive_architecture/cognitive_architecture/cognitive_architecture").resolve()))

from src.retrieval_engine import RetrievalEngine

class MockGraph:
    def get_all_nodes(self): return []

re_engine = RetrievalEngine(MockGraph())
print("Concepts:", re_engine.extract_concepts("what is Brandon"))
print("Concepts:", re_engine.extract_concepts("what do you know about Brandon"))
