#!/usr/bin/env python3
import argparse
import glob
import os
import re
import time
from types import SimpleNamespace
from typing import List, Optional

import torch

from gate_readout.ffnn_modular.analysis_core import run_checkpoint_analysis
from gate_readout.ffnn_modular.common import ensure_dir, save_json, set_seed, str2bool, enable_speed_flags
from gate_readout.ffnn_modular.model_data import build_loaders, default_gate_sites_all, ffnn_truegates


def _parse_epochs(s: Optional[str]) -> Optional[List[int]]:
    if s is None or str(s).strip() == "":
        return None
    out = []
    for tok in str(s).split(","):
        t = tok.strip()
        if not t:
            continue
        out.append(int(t))
    return sorted(set(out))


def _epoch_from_path(path: str) -> int:
    m = re.search(r"epoch_(\d+)\.pt$", os.path.basename(path))
    if m is None:
        return -1
    return int(m.group(1))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", type=str, required=True, help="Training run dir containing checkpoints/")
    ap.add_argument("--analysis_out", type=str, default=None, help="Defaults to <run_dir>/analysis")
    ap.add_argument("--epochs", type=str, default=None, help="Comma list, e.g. 10,50,100. Default: all checkpoints")

    ap.add_argument("--dataset", type=str, default="svhn", choices=["svhn", "mnist", "fashionmnist", "cifar10", "cifar100"])
    ap.add_argument("--root", type=str, default="./data")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--eval_batch_size", type=int, default=1024)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--prefetch_factor", type=int, default=4)
    ap.add_argument("--no_normalize", action="store_true", default=False)

    ap.add_argument("--amp_dtype", type=str, default="bf16", choices=["bf16", "fp16", "none"])
    ap.add_argument("--tf32", type=str2bool, default=True)

    ap.add_argument("--use_all_sites", type=str2bool, default=True)
    ap.add_argument("--sites", type=str, nargs="+", default=["relus.0"])

    ap.add_argument("--gate_mode", type=str, default="relu", choices=["relu", "topk", "tau"])
    ap.add_argument("--tau", type=float, default=0.0)
    ap.add_argument("--topk", type=int, default=128)

    ap.add_argument("--do_gate_cont", type=str2bool, default=True)
    ap.add_argument("--do_gate_bin", type=str2bool, default=True)
    ap.add_argument("--do_gate_rp512", type=str2bool, default=True)
    ap.add_argument("--do_mag", type=str2bool, default=True)
    ap.add_argument("--do_gates_plus_mag", type=str2bool, default=True)
    ap.add_argument("--do_gates_plus_mag_joint_rp512", action="store_true", default=False)
    ap.add_argument("--mag_stat", type=str, default="mean", choices=["mean", "l2"])
    ap.add_argument("--rp_seed", type=int, default=123)

    ap.add_argument("--mag_scramble_mode", type=str, default="draw_pos", choices=["off", "shuffle_pos", "draw_pos"])
    ap.add_argument("--mag_scramble_draw_mode", type=str, default="permute_batch_pool", choices=["permute_batch_pool", "normal_match_meanvar"])
    ap.add_argument("--mag_scramble_sites", type=str, default="all", choices=["all", "last", "custom"])
    ap.add_argument("--mag_scramble_sites_list", type=str, nargs="+", default=None)
    ap.add_argument("--mag_scramble_seed", type=int, default=777)
    ap.add_argument("--causal_scramble", type=str2bool, default=True)

    ap.add_argument("--gate_perm_enable", type=str2bool, default=False)
    ap.add_argument("--gate_perm_sites", type=str, default="all", choices=["all", "last", "custom"])
    ap.add_argument("--gate_perm_sites_list", type=str, nargs="+", default=None)
    ap.add_argument("--gate_perm_forward", type=str2bool, default=False)
    ap.add_argument("--gate_perm_seed", type=int, default=12345)
    ap.add_argument("--gate_perm_swaps_per_row", type=float, default=16.0)
    ap.add_argument("--gate_perm_max_tries_per_accept", type=int, default=50)
    ap.add_argument("--gate_perm_curve_points", type=int, default=10)
    ap.add_argument("--gate_perm_move", type=str, default="double", choices=["double", "cycle"])
    ap.add_argument("--gate_perm_cycle_L", type=int, default=8)
    ap.add_argument("--gate_perm_objective", type=str, default="uniform", choices=["uniform", "min_overlap", "max_score"])
    ap.add_argument("--gate_perm_temp0", type=float, default=0.2)
    ap.add_argument("--gate_perm_temp_decay", type=float, default=0.999999)
    ap.add_argument("--gate_perm_bias_medium_rows", type=str2bool, default=True)
    ap.add_argument("--probe_under_gate_perm", type=str2bool, default=False)

    ap.add_argument("--base_eval_max", type=int, default=0)
    ap.add_argument("--ridge_lambda", type=float, default=1e-2)
    ap.add_argument("--probe_train_max", type=int, default=50000)
    ap.add_argument("--probe_test_max", type=int, default=10000)
    ap.add_argument("--accum_dtype", type=str, default="fp32", choices=["fp32", "fp64"])
    ap.add_argument("--dim_analysis_enable", type=str2bool, default=True)
    ap.add_argument("--dim_analysis_dims", type=str, default="8,16,32,64,128,256,512,1024,2048")
    ap.add_argument("--dim_analysis_recovery", type=str, default="50,75,90,95,100")
    ap.add_argument("--kernel_rank_enable", type=str2bool, default=True)
    ap.add_argument("--kernel_rank_max_items", type=int, default=512)
    ap.add_argument("--find_min_circuit", type=str2bool, default=True)
    ap.add_argument("--circuit_feature_mode", type=str, default="gates_cont_full", choices=["gates_cont_full", "gates_bin_full"])
    ap.add_argument("--circuit_target_frac", type=float, default=0.95)
    ap.add_argument("--circuit_chunk_size", type=int, default=512)
    ap.add_argument("--circuit_eval_subsample_train", type=int, default=30000)
    ap.add_argument("--circuit_eval_subsample_test", type=int, default=2000)
    ap.add_argument("--circuit_confirm_every", type=int, default=5)
    ap.add_argument("--circuit_seed", type=int, default=0)
    ap.add_argument("--circuit_cleanup_max_passes", type=int, default=2)
    ap.add_argument("--circuit_train_max", type=int, default=50000)
    ap.add_argument("--circuit_test_max", type=int, default=10000)
    ap.add_argument("--do_region_decomp", type=str2bool, default=True)
    ap.add_argument("--region_use_circuit", type=str2bool, default=True)
    ap.add_argument("--region_top_regions", type=int, default=200)
    ap.add_argument("--region_cover_mass", type=float, default=0.90)
    ap.add_argument("--region_adj_hamming", type=int, default=1)
    ap.add_argument("--rule_precision", type=float, default=0.95)
    ap.add_argument("--rule_max_literals", type=int, default=32)
    ap.add_argument("--do_factorization", type=str2bool, default=True)
    ap.add_argument("--factor_K", type=str, default="16,32,64")
    ap.add_argument("--factor_use_circuit", type=str2bool, default=True)
    ap.add_argument("--factor_steps", type=int, default=1200)
    ap.add_argument("--factor_batch_size", type=int, default=1024)
    ap.add_argument("--factor_lr", type=float, default=0.002)
    ap.add_argument("--factor_weight_decay", type=float, default=1e-6)
    ap.add_argument("--factor_sparse_v", type=float, default=1e-4)

    # Post-hoc factor analyses (C1/C2)
    ap.add_argument("--factor_analysis_K", type=int, default=64, help="Preferred K artifact (factors_K{K}.pt) for C1/C2.")
    ap.add_argument("--factor_saliency_enable", type=str2bool, default=False)
    ap.add_argument("--factor_saliency_factor_ids", type=str, default="0,1,2")
    ap.add_argument("--factor_saliency_num_images", type=int, default=32)
    ap.add_argument("--factor_saliency_dataset_split", type=str, default="test", choices=["test", "train"])
    ap.add_argument("--factor_saliency_site_mode", type=str, default="gates_cont_full", choices=["gates_cont_full", "gates_bin_full"])
    ap.add_argument("--factor_saliency_method", type=str, default="grad", choices=["grad", "ig"])
    ap.add_argument("--factor_saliency_ig_steps", type=int, default=32)
    ap.add_argument("--factor_saliency_output_dir", type=str, default="")
    ap.add_argument("--factor_saliency_max_items", type=int, default=0, help="Optional cap for score-ranking pass (0=all).")

    ap.add_argument("--factor_activation_max_enable", type=str2bool, default=False)
    ap.add_argument("--factor_activation_max_factor_ids", type=str, default="0,1,2")
    ap.add_argument("--factor_activation_max_dataset_split", type=str, default="test", choices=["test", "train"])
    ap.add_argument("--factor_activation_max_steps", type=int, default=500)
    ap.add_argument("--factor_activation_max_lr", type=float, default=0.05)
    ap.add_argument("--factor_activation_max_init", type=str, default="noise", choices=["noise", "mean_image", "random_real"])
    ap.add_argument("--factor_activation_max_jitter", type=int, default=2)
    ap.add_argument("--factor_activation_max_l2", type=float, default=1e-4)
    ap.add_argument("--factor_activation_max_tv", type=float, default=1e-3)
    ap.add_argument("--factor_activation_max_bound", type=str, default="clamp", choices=["clamp", "tanh"])
    ap.add_argument("--factor_activation_max_output_dir", type=str, default="")
    ap.add_argument("--factor_activation_max_snapshot_every", type=int, default=50)
    ap.add_argument("--factor_activation_max_site_mode", type=str, default="gates_cont_full", choices=["gates_cont_full", "gates_bin_full"])

    # Perturbation gate-stability analysis.
    ap.add_argument("--perturb_gate_stability_enable", type=str2bool, default=False)
    ap.add_argument("--perturb_gate_stability_num_samples", type=int, default=32)
    ap.add_argument("--perturb_gate_stability_max_items", type=int, default=10000)
    ap.add_argument("--perturb_gate_stability_gauss_sigma", type=float, default=0.05)
    ap.add_argument("--perturb_gate_stability_eps", type=float, default=0.10)
    ap.add_argument("--perturb_gate_stability_aug_shift", type=int, default=2)
    ap.add_argument("--perturb_gate_stability_aug_flip_prob", type=float, default=0.5)
    ap.add_argument("--perturb_gate_stability_aug_noise_std", type=float, default=0.01)
    ap.add_argument("--perturb_gate_stability_output_dir", type=str, default="")
    return ap


def main():
    args = build_parser().parse_args()
    if args.use_all_sites:
        args.sites = default_gate_sites_all(args.depth)

    if args.analysis_out is None:
        args.analysis_out = os.path.join(args.run_dir, "analysis")
    ensure_dir(args.analysis_out)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    enable_speed_flags(device, tf32=args.tf32)
    print(f"[analyze] device={device}")

    _, train_eval_loader, test_loader, num_classes, num_total_samples = build_loaders(args)
    input_dim = 3 * 32 * 32

    ckpt_dir = os.path.join(args.run_dir, "checkpoints")
    ckpt_paths = sorted(glob.glob(os.path.join(ckpt_dir, "epoch_*.pt")), key=_epoch_from_path)
    wanted = _parse_epochs(args.epochs)
    if wanted is not None:
        wanted_set = set(wanted)
        ckpt_paths = [p for p in ckpt_paths if _epoch_from_path(p) in wanted_set]

    if len(ckpt_paths) == 0:
        raise RuntimeError(f"No checkpoints found in {ckpt_dir}")
    print(f"[analyze] found {len(ckpt_paths)} checkpoint(s)")

    results = {
        "run_dir": args.run_dir,
        "analysis_args": vars(args),
        "checkpoints": {},
    }

    for path in ckpt_paths:
        t_ckpt = time.time()
        ckpt = torch.load(path, map_location=device)
        epoch = int(ckpt.get("epoch", _epoch_from_path(path)))
        global_step = int(ckpt.get("global_step", 0))

        model = ffnn_truegates(input_dim=input_dim, width=args.width, depth=args.depth, num_classes=num_classes).to(device)
        model.load_state_dict(ckpt["model_state"], strict=True)
        model.eval()

        print(f"Analyzing epoch {epoch} from {os.path.basename(path)}")
        out = run_checkpoint_analysis(
            model=model,
            epoch=epoch,
            global_step=global_step,
            num_total_samples=num_total_samples,
            train_eval_loader=train_eval_loader,
            test_loader=test_loader,
            num_classes=num_classes,
            device=device,
            args=SimpleNamespace(**vars(args)),
        )
        results["checkpoints"][f"epoch_{epoch:04d}"] = out
        save_json(results, os.path.join(args.analysis_out, "results.json"))
        print(f"[analyze] finished epoch {epoch} in {time.time() - t_ckpt:.1f}s")

    print(f"Done. Analysis written to {os.path.join(args.analysis_out, 'results.json')}")


if __name__ == "__main__":
    main()
