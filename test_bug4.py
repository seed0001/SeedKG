import sys
from pathlib import Path
sys.path.insert(0, str(Path("c:/Users/travi/Downloads/cognitive_architecture/cognitive_architecture/cognitive_architecture").resolve()))

from src.orchestrator import Orchestrator

def main():
    vault_path = "c:/Users/travi/Downloads/cognitive_architecture/cognitive_architecture/cognitive_architecture/vault"
    orch = Orchestrator(vault_path)
    
    text = "do you know why you were created"
    trace = orch.process(text)
    print("Route:", trace.query_route)
    print("Response:", trace.response)

if __name__ == "__main__":
    main()
