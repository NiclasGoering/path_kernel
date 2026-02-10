#!/usr/bin/env python3
"""
Merge results from distributed ResNet18 intervention experiments.
Combines results.json files from multiple GPU runs into a single unified result.
"""
import json
import os
import argparse
import glob
from collections import defaultdict


def merge_results(input_dirs, output_dir):
    """Merge results from multiple GPU directories."""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Collect all results.json files
    all_results = []
    for pattern in input_dirs:
        # Handle glob patterns
        dirs = glob.glob(pattern)
        for d in dirs:
            results_file = os.path.join(d, "results.json")
            if os.path.exists(results_file):
                print(f"Loading: {results_file}")
                with open(results_file, 'r') as f:
                    all_results.append(json.load(f))
    
    if not all_results:
        print("ERROR: No results.json files found!")
        return
    
    print(f"\nFound {len(all_results)} result files")
    
    # Use first result as base
    merged = all_results[0].copy()
    
    # Merge per_site data (should be identical across runs, use first)
    # Merge conditions (aggregate from all runs)
    merged_conditions = {}
    conditions_order = set()
    
    for result in all_results:
        for cond_name, cond_data in result.get("conditions", {}).items():
            if cond_name not in merged_conditions:
                merged_conditions[cond_name] = cond_data
            conditions_order.add(cond_name)
    
    merged["conditions"] = merged_conditions
    merged["conditions_order"] = sorted(list(conditions_order))
    
    # Save merged result
    output_file = os.path.join(output_dir, "results.json")
    with open(output_file, 'w') as f:
        json.dump(merged, f, indent=2)
    
    print(f"\nMerged results saved to: {output_file}")
    print(f"Total conditions: {len(merged_conditions)}")
    print(f"Conditions: {merged['conditions_order']}")
    
    # Copy/merge plots (just copy from first dir for now, or regenerate)
    print(f"\nTo regenerate plots, run:")
    print(f"  python -c \"")
    print(f"import json")
    print(f"import sys")
    print(f"sys.path.insert(0, 'analytics2')")
    print(f"from importlib import import_module")
    print(f"spec = import_module('3101_resnet')")
    print(f"with open('{output_file}', 'r') as f:")
    print(f"    results = json.load(f)")
    print(f"spec.plot_summary('{output_dir}', results)")
    print(f"\"")


def main():
    parser = argparse.ArgumentParser(description="Merge distributed ResNet18 experiment results")
    parser.add_argument("--input_dirs", type=str, nargs="+", required=True,
                       help="Input directories (can use wildcards, e.g., out_*_gpu*)")
    parser.add_argument("--output", type=str, required=True,
                       help="Output directory for merged results")
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("MERGING DISTRIBUTED RESULTS")
    print("=" * 80)
    
    merge_results(args.input_dirs, args.output)
    
    print("\n" + "=" * 80)
    print("MERGE COMPLETE!")
    print("=" * 80)


if __name__ == "__main__":
    main()
