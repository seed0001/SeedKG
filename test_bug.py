import sys
from pathlib import Path
sys.path.insert(0, str(Path("c:/Users/travi/Downloads/cognitive_architecture/cognitive_architecture/cognitive_architecture").resolve()))

from src.orchestrator import Orchestrator

def main():
    vault_path = "c:/Users/travi/Downloads/cognitive_architecture/cognitive_architecture/cognitive_architecture/vault"
    orch = Orchestrator(vault_path)
    
    text = "I think you're going to be the world's first interactive notebook that actually remember stuff cleanly and actually teaches people how to speak a little more efficiently without even realizing it"
    
    print("Testing long comment...")
    trace = orch.process(text)
    
    print("Route:", trace.query_route)
    print("Engine:", trace.engine_name)
    print("Response length:", len(trace.response))
    print("Response:", repr(trace.response))
    
    print("\nTesting conversational comment...")
    trace2 = orch.process("I guess that kind of made you speechless huh")
    print("Route2:", trace2.query_route)
    print("Response2:", repr(trace2.response))

if __name__ == "__main__":
    main()
