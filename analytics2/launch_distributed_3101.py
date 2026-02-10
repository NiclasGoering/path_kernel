#!/usr/bin/env python3
"""
Distributed launcher for 3101_resnet.py
Splits intervention patterns across multiple GPUs and runs them in parallel.
"""
import os
import sys
import subprocess
import argparse
from itertools import combinations
import time

def generate_patterns(sites, include_pairs):
    """Generate all intervention patterns that will be tested."""
    patterns = [("baseline", [])]
    
    # Individual sites
    for site in sites:
        short_name = site.replace("layer", "L").replace(".", "_")
        patterns.append((f"perm_{short_name}", [site]))
    
    # Pairs if requested
    if include_pairs and len(sites) > 1:
        for site1, site2 in combinations(sites, 2):
            name1 = site1.replace("layer", "L").replace(".", "_")
            name2 = site2.replace("layer", "L").replace(".", "_")
            patterns.append((f"perm_{name1}_{name2}", [site1, site2]))
    
    # All combined if multiple sites
    if len(sites) > 1:
        all_sites_name = "_".join([s.replace("layer", "L").replace(".", "_") for s in sites])
        if len(all_sites_name) > 40:
            all_sites_name = f"all_{len(sites)}sites"
        patterns.append((f"perm_{all_sites_name}", sites))
    
    return patterns


def split_patterns(patterns, num_gpus):
    """Split patterns into roughly equal chunks for each GPU."""
    # Baseline should be run on GPU 0 only (all others need it)
    baseline = [p for p in patterns if p[0] == "baseline"]
    non_baseline = [p for p in patterns if p[0] != "baseline"]
    
    # Split non-baseline patterns
    chunk_size = (len(non_baseline) + num_gpus - 1) // num_gpus
    chunks = []
    for i in range(num_gpus):
        start = i * chunk_size
        end = min(start + chunk_size, len(non_baseline))
        if i == 0:
            # GPU 0 also runs baseline
            chunks.append(baseline + non_baseline[start:end])
        else:
            chunks.append(non_baseline[start:end])
    
    return chunks


def launch_job(gpu_id, patterns, sites, args, log_dir, available_gpus):
    """Launch a single job on a specific GPU."""
    # Create output directory for this GPU
    outdir = f"{args.outdir}_gpu{gpu_id}"
    os.makedirs(outdir, exist_ok=True)
    
    # Build pattern filter argument (we'll need to modify the main script to support this)
    # For now, we'll run full script but on different GPUs with different output dirs
    pattern_names = [p[0] for p in patterns]
    pattern_filter = ",".join(pattern_names)
    
    # Determine which physical GPU to use
    physical_gpu = available_gpus[gpu_id] if available_gpus else gpu_id
    
    # Build command - always use cuda:0 since we'll set CUDA_VISIBLE_DEVICES to one GPU
    cmd = [
        "python", "analytics2/3101_resnet.py",
        "--device", "cuda:0",
        "--outdir", outdir,
        "--sites"
    ] + sites
    
    if args.include_pairs:
        cmd.append("--include_pairs")
    
    # Add other arguments
    cmd.extend([
        "--swaps_per_row", str(args.swaps_per_row),
        "--scramble_move", args.scramble_move,
        "--recovery_mode", args.recovery_mode,
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--refit_epochs_fc", str(args.refit_epochs_fc),
        "--refit_epochs_downstream", str(args.refit_epochs_downstream),
        "--log_every", str(args.log_every),
    ])
    
    # Add pattern filter (we'll need to add this support to main script)
    cmd.extend(["--pattern_filter", pattern_filter])
    
    # Log file
    log_file = os.path.join(log_dir, f"gpu{gpu_id}.log")
    
    print(f"Launching GPU {gpu_id} (physical GPU {physical_gpu}) with {len(patterns)} patterns: {pattern_names[:3]}{'...' if len(patterns) > 3 else ''}")
    print(f"  Output: {outdir}")
    print(f"  Log: {log_file}")
    
    # Launch process
    with open(log_file, "w") as log:
        env = os.environ.copy()
        # Set CUDA_VISIBLE_DEVICES to only the physical GPU for this job
        # This way each process sees only one GPU as cuda:0
        env["CUDA_VISIBLE_DEVICES"] = str(physical_gpu)
        proc = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            cwd="/home/goring/path_kernel"
        )
    
    return proc, log_file


def main():
    parser = argparse.ArgumentParser(description="Distributed launcher for ResNet18 intervention experiments")
    parser.add_argument("--num_gpus", type=int, default=4, help="Number of GPUs to use")
    parser.add_argument("--sites", type=str, nargs="+", 
                       default=["bn1", "layer1.0.bn1", "layer1.1.bn1", "layer2.0.bn1", "layer2.1.bn1",
                               "layer3.0.bn1", "layer3.1.bn1", "layer4.0.bn1", "layer4.1.bn1"],
                       help="Sites to test")
    parser.add_argument("--include_pairs", action="store_true", help="Include pairwise combinations")
    parser.add_argument("--outdir", type=str, default="./out_resnet18_distributed",
                       help="Base output directory (will create gpu0, gpu1, etc. subdirs)")
    parser.add_argument("--swaps_per_row", type=float, default=5.0)
    parser.add_argument("--scramble_move", type=str, default="double", choices=["double", "cycle"])
    parser.add_argument("--recovery_mode", type=str, default="oracle", choices=["none", "oracle", "teacher"])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--refit_epochs_fc", type=int, default=10)
    parser.add_argument("--refit_epochs_downstream", type=int, default=30)
    parser.add_argument("--log_every", type=int, default=5)
    
    args = parser.parse_args()
    
    # Generate all patterns
    print("=" * 80)
    print("DISTRIBUTED LAUNCHER FOR RESNET18 INTERVENTION EXPERIMENTS")
    print("=" * 80)
    print(f"\nSites: {args.sites}")
    print(f"Include pairs: {args.include_pairs}")
    print(f"Number of GPUs: {args.num_gpus}")
    
    patterns = generate_patterns(args.sites, args.include_pairs)
    print(f"\nTotal patterns to test: {len(patterns)}")
    for i, (name, sites) in enumerate(patterns[:10]):
        print(f"  {i+1}. {name}: {sites if sites else '[no intervention]'}")
    if len(patterns) > 10:
        print(f"  ... and {len(patterns) - 10} more")
    
    # Split across GPUs
    chunks = split_patterns(patterns, args.num_gpus)
    print(f"\nPattern distribution:")
    for i, chunk in enumerate(chunks):
        print(f"  GPU {i}: {len(chunk)} patterns")
    
    # Detect available GPUs from CUDA_VISIBLE_DEVICES
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", None)
    if cuda_visible:
        available_gpus = [int(x) for x in cuda_visible.split(",")]
        print(f"\nDetected CUDA_VISIBLE_DEVICES: {available_gpus}")
        if len(available_gpus) < args.num_gpus:
            print(f"WARNING: Only {len(available_gpus)} GPUs available, but {args.num_gpus} requested")
            args.num_gpus = len(available_gpus)
    else:
        available_gpus = list(range(args.num_gpus))
        print(f"\nNo CUDA_VISIBLE_DEVICES set, using GPUs: {available_gpus}")
    
    # Create log directory
    log_dir = f"{args.outdir}_logs"
    os.makedirs(log_dir, exist_ok=True)
    
    # Launch jobs
    print(f"\n{'=' * 80}")
    print("LAUNCHING JOBS")
    print("=" * 80)
    
    processes = []
    log_files = []
    
    for gpu_id, chunk in enumerate(chunks):
        if len(chunk) == 0:
            continue
        proc, log_file = launch_job(gpu_id, chunk, args.sites, args, log_dir, available_gpus)
        processes.append((gpu_id, proc))
        log_files.append((gpu_id, log_file))
        time.sleep(2)  # Small delay between launches
    
    print(f"\nAll jobs launched! Monitoring progress...")
    print(f"Log files: {log_dir}/gpu*.log")
    print(f"To monitor: tail -f {log_dir}/gpu0.log")
    print(f"\nWaiting for completion...")
    
    # Wait for all processes
    try:
        for gpu_id, proc in processes:
            proc.wait()
            print(f"GPU {gpu_id} finished!")
    except KeyboardInterrupt:
        print("\n\nInterrupted! Killing all processes...")
        for gpu_id, proc in processes:
            proc.kill()
        sys.exit(1)
    
    print("\n" + "=" * 80)
    print("ALL JOBS COMPLETED!")
    print("=" * 80)
    print(f"\nResults saved to:")
    for i in range(args.num_gpus):
        outdir = f"{args.outdir}_gpu{i}"
        if os.path.exists(outdir):
            print(f"  GPU {i}: {outdir}/")
    
    print(f"\nTo merge results, run:")
    print(f"  python analytics2/merge_distributed_results.py --input_dirs {args.outdir}_gpu* --output {args.outdir}_merged")


if __name__ == "__main__":
    main()
