import sys
import time
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path("c:/Users/travi/Downloads/cognitive_architecture/cognitive_architecture/cognitive_architecture").resolve()))

from src.orchestrator import Orchestrator

def main():
    vault_path = "c:/Users/travi/Downloads/cognitive_architecture/cognitive_architecture/cognitive_architecture/vault"
    orch = Orchestrator(vault_path)
    
    # 1. Cold query (should be a cache miss)
    query = "who created you"
    print("Running cold query...")
    t_start = time.perf_counter()
    trace1 = orch.process(query)
    t_cold = (time.perf_counter() - t_start) * 1000
    print(f"Cold query response: {trace1.response!r}")
    print(f"Cold query processing_time_ms: {trace1.processing_time_ms} ms")
    print(f"Cold query actual duration: {t_cold:.2f} ms")
    print(f"Intent cache size: {len(orch._intent_cache)}")
    print(f"Response cache size: {len(orch._response_cache)}")
    
    # 2. Warm query (should be a cache hit)
    print("\nRunning warm query...")
    t_start = time.perf_counter()
    trace2 = orch.process(query)
    t_warm = (time.perf_counter() - t_start) * 1000
    print(f"Warm query response: {trace2.response!r}")
    print(f"Warm query processing_time_ms: {trace2.processing_time_ms} ms")
    print(f"Warm query actual duration: {t_warm:.2f} ms")
    
    # Assertions for cache hit
    assert trace2.processing_time_ms == 0.0, f"Expected processing_time_ms to be 0.0, got {trace2.processing_time_ms}"
    assert trace1.response == trace2.response, "Responses should match"
    assert t_warm < 5.0, f"Expected warm query to complete in < 5ms, got {t_warm:.2f}ms"
    print("Cache hit successfully verified!")

    # 3. Write query (should clear the caches)
    print("\nRunning write query...")
    write_query = "a cat is a domestic animal"
    trace_write = orch.process(write_query)
    print(f"Write query response: {trace_write.response!r}")
    print(f"Intent cache size after write: {len(orch._intent_cache)}")
    print(f"Response cache size after write: {len(orch._response_cache)}")
    
    # Assertions for cache invalidation
    assert len(orch._intent_cache) == 0, f"Expected empty intent cache, got {len(orch._intent_cache)}"
    assert len(orch._response_cache) == 0, f"Expected empty response cache, got {len(orch._response_cache)}"
    print("Cache invalidation successfully verified!")

    # 4. Query again (should be a cache miss again)
    print("\nRunning query after cache invalidation...")
    t_start = time.perf_counter()
    trace3 = orch.process(query)
    t_post_write = (time.perf_counter() - t_start) * 1000
    print(f"Post-write query response: {trace3.response!r}")
    print(f"Post-write query processing_time_ms: {trace3.processing_time_ms} ms")
    print(f"Post-write query actual duration: {t_post_write:.2f} ms")
    assert trace3.processing_time_ms > 0.0, "Expected cache miss after invalidation"
    print("All tests passed successfully!")

if __name__ == "__main__":
    main()
