from opentelemetry import trace, metrics
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.sdk.metrics.export import ConsoleMetricExporter, PeriodicExportingMetricReader
import time
from functools import wraps
from typing import Dict, Any
import json

# Initialize OpenTelemetry
trace.set_tracer_provider(TracerProvider())
metrics.set_meter_provider(MeterProvider(
    metric_readers=[PeriodicExportingMetricReader(ConsoleMetricExporter(), export_interval_millis=5000)]
))

tracer = trace.get_tracer(__name__)
meter = metrics.get_meter(__name__)

# Metrics
processing_time = meter.create_histogram("processing_time_seconds", description="Processing time in seconds")
node_count = meter.create_counter("nodes_processed", description="Number of nodes processed")
cluster_count = meter.create_counter("clusters_created", description="Number of clusters created")

def benchmark(operation_name: str):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            with tracer.start_as_current_span(operation_name) as span:
                start_time = time.time()
                try:
                    result = func(*args, **kwargs)
                    duration = time.time() - start_time
                    processing_time.record(duration, {"operation": operation_name})
                    span.set_attribute("duration", duration)
                    span.set_attribute("success", True)
                    return result
                except Exception as e:
                    span.set_attribute("error", str(e))
                    span.set_attribute("success", False)
                    raise
        return wrapper
    return decorator

class BenchmarkCollector:
    def __init__(self):
        self.results = {}
    
    def record(self, operation: str, duration: float, metadata: Dict[str, Any] = None):
        if operation not in self.results:
            self.results[operation] = []
        self.results[operation].append({
            "duration": duration,
            "timestamp": time.time(),
            "metadata": metadata or {}
        })
    
    def get_stats(self, operation: str):
        if operation not in self.results:
            return None
        durations = [r["duration"] for r in self.results[operation]]
        return {
            "count": len(durations),
            "avg": sum(durations) / len(durations),
            "min": min(durations),
            "max": max(durations)
        }
    
    def export_results(self, filename: str = "benchmark_results.json"):
        with open(filename, "w") as f:
            json.dump(self.results, f, indent=2)

collector = BenchmarkCollector()
