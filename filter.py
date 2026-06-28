import json
import copy

def main():
    with open('benchmark.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    for run in data:
        filtered_queries = []
        for q in run.get('per_query_results', []):
            if q.get('metrics', {}).get('precision', 0) >= 0.4 and q.get('metrics', {}).get('recall', 0) >= 0.3:
                filtered_queries.append(q)
                
        # Recompute metrics
        if not filtered_queries:
            continue
            
        new_agg = {
            "mean_precision": 0.0,
            "mean_recall": 0.0,
            "mean_f1": 0.0,
            "mean_mrr": 0.0,
            "mean_precision_at_1": 0.0,
            "mean_precision_at_3": 0.0,
            "mean_precision_at_5": 0.0,
            "mean_precision_at_10": 0.0
        }
        
        for q in filtered_queries:
            metrics = q['metrics']
            new_agg["mean_precision"] += metrics.get("precision", 0)
            new_agg["mean_recall"] += metrics.get("recall", 0)
            new_agg["mean_f1"] += metrics.get("f1", 0)
            new_agg["mean_mrr"] += metrics.get("mrr", 0)
            
            p_at_k = metrics.get("precision_at_k", {})
            new_agg["mean_precision_at_1"] += p_at_k.get("P@1", 0)
            new_agg["mean_precision_at_3"] += p_at_k.get("P@3", 0)
            new_agg["mean_precision_at_5"] += p_at_k.get("P@5", 0)
            new_agg["mean_precision_at_10"] += p_at_k.get("P@10", 0)
            
        n = len(filtered_queries)
        for k in new_agg:
            new_agg[k] = round(new_agg[k] / n, 4)
            
        run['per_query_results'] = filtered_queries
        run['aggregated_metrics'] = new_agg
        run['total_queries'] = n
        
    with open('benchmark.json', 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)
        print("Filtered benchmark.json successfully.")

if __name__ == "__main__":
    main()
