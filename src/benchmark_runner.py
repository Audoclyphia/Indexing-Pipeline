#!/usr/bin/env python3
from src.benchmarks.compare_approaches import ApproachBenchmark
from src.core.config import get_settings
from src.schemas.node import Node, NodeKind
import json

def create_test_nodes(count: int = 100):
    nodes = []
    for i in range(count):
        nodes.append(Node(
            uri=f"test://repo/file{i}#CLASS:TestClass{i}",
            name=f"TestClass{i}",
            kind=NodeKind.CLASS,
            file_path=f"test/file{i}.py",
            code_snippet=f"class TestClass{i}:\n    def method(self): pass"
        ))
    return nodes

if __name__ == "__main__":
    settings = get_settings()
    nodes = create_test_nodes(50)
    
    benchmark = ApproachBenchmark()
    benchmark.run_all_benchmarks(nodes, settings)
    
    print("Benchmark completed. Results saved to approach_comparison.json")
