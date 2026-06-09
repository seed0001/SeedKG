import sys
from pathlib import Path
sys.path.insert(0, str(Path("c:/Users/travi/Downloads/cognitive_architecture/cognitive_architecture/cognitive_architecture").resolve()))

from src.orchestrator import Orchestrator

def main():
    vault_path = "c:/Users/travi/Downloads/cognitive_architecture/cognitive_architecture/cognitive_architecture/vault"
    orch = Orchestrator(vault_path)
    
    # 1. Ask about Brandon
    t1 = orch.process("what is Brandon")
    print("\n[T1] what is Brandon")
    print("Response:", t1.response)
    print("Active Entities:", orch.conversation_state.active_entities)
    
    # 2. Teach about Brandon using a pronoun
    t2 = orch.process("he is a vibe coder")
    print("\n[T2] he is a vibe coder")
    print("Response:", t2.response)
    print("Parsed concepts:", t2.parsed_concepts)
    print("Active Entities:", orch.conversation_state.active_entities)
    
    # 3. Check what was taught
    t3 = orch.process("what is Brandon")
    print("\n[T3] what is Brandon")
    print("Response:", t3.response)

if __name__ == "__main__":
    main()
