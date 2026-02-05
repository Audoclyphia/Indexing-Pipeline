from src.core.observability import BenchmarkCollector, benchmark
from src.components.clustering.strategy import ClusteringStrategy
from src.components.clustering.algo import ClusterGenerator
from src.components.semantic_engine.generator import SemanticEngine
from src.components.semantic_engine.batch_generator import BatchSemanticEngine
from src.components.semantic_engine.smart_batch_generator import SmartBatchSemanticEngine
import time
from typing import List
from src.schemas.node import Node

class ApproachBenchmark:
    def __init__(self):
        self.collector = BenchmarkCollector()
    
    @benchmark("clustering_full_vs_incremental")
    def compare_clustering(self, nodes: List[Node], settings):
        # Test full clustering
        start = time.time()
        strategy = ClusteringStrategy(settings)
        strategy._full_recluster(nodes)
        full_time = time.time() - start
        
        # Test incremental (if applicable)
        start = time.time()
        strategy._incremental_assign(nodes)
        incremental_time = time.time() - start
        
        self.collector.record("clustering_full", full_time, {"nodes": len(nodes)})
        self.collector.record("clustering_incremental", incremental_time, {"nodes": len(nodes)})
    
    @benchmark("semantic_engines_comparison")
    def compare_semantic_engines(self, nodes: List[Node], settings):
        engines = [
            ("single", SemanticEngine(settings)),
            ("batch", BatchSemanticEngine(settings)),
            ("smart_batch", SmartBatchSemanticEngine(settings))
        ]
        
        for name, engine in engines:
            start = time.time()
            engine.generate_semantics(nodes[:10])  # Test with subset
            duration = time.time() - start
            self.collector.record(f"semantic_{name}", duration, {"nodes": 10})
    
    def run_all_benchmarks(self, nodes: List[Node], settings):
        self.compare_clustering(nodes, settings)
        self.compare_semantic_engines(nodes, settings)
        self.collector.export_results("approach_comparison.json")
        
        # Print summary
        for operation in ["clustering_full", "clustering_incremental", "semantic_single", "semantic_batch", "semantic_smart_batch"]:
            stats = self.collector.get_stats(operation)
            if stats:
                print(f"{operation}: avg={stats['avg']:.3f}s, min={stats['min']:.3f}s, max={stats['max']:.3f}s")
