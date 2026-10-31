import argparse
import os
import subprocess
import sys
import time

PHASE5_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(PHASE5_DIR))

CONFIG_DIR = os.path.join(ROOT, "src", "configs")
RUNS_DIR = os.path.join(ROOT, "runs")
DATA_ROOT = os.path.join(ROOT, "data")
PREDICTIONS_SUBDIR = "predictions"
PHASE5_SUBDIR = "phase5"

TIERS = {
    1: [("supervised_only", 0)],
    2: [("supervised_only", 1), ("supervised_only", 2),
        ("proposed_extra", 0), ("proposed_extra", 1), ("proposed_extra", 2)],
    3: [("s2_only", 0), ("s1_only", 0), ("proposed_lam0p1", 0),
        ("supervised_half", 0), ("ds_unet_high", 0), ("ds_unet_low", 0)],
    4: [("supervised_final_labels", 0),
        ("supervised_frac10", 0), ("supervised_frac40", 0),
        ("proposed_frac10", 0), ("proposed_frac40", 0),
        ("supervised_frac10_s7", 0), ("proposed_frac10_s7", 0)],
}

TIER_NOTES = {
    1: "the headline model, and the only checkpoint the maps need",
    2: "the three seed spread on both arms, which is what RQ2 rests on",
    3: "Stage A, the modality and capacity comparisons",
    4: "Stage C label ablation and Stage D label fractions",
}


def run(cmd, log_path):
    print(f"exec={' '.join(cmd)}")
    start = time.time()
    with open(log_path, "a") as log:
        log.write(f"\ncmd={' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    elapsed = round(time.time() - start, 1)
    print(f"rc={proc.returncode}_seconds={elapsed}_log={log_path}")
    return proc.returncode == 0


def run_dir(name, seed):
    return os.path.join(RUNS_DIR, f"{name}_seed{seed}")


def train_one(name, seed, force, log_path):
    out = run_dir(name, seed)
    ckpt = os.path.join(out, "best.pt")
    if os.path.exists(ckpt) and not force:
        print(f"skip_train={name}_seed{seed}_checkpoint_exists")
        return True
    cfg = os.path.join(CONFIG_DIR, f"{name}.yaml")
    if not os.path.exists(cfg):
        print(f"missing_config={cfg}")
        return False
    return run([sys.executable, "-m", "src.training.train",
                "--config", cfg, "--seed", str(seed)], log_path)


def evaluate_one(name, seed, force, log_path):
    out = run_dir(name, seed)
    ckpt = os.path.join(out, "best.pt")
    if not os.path.exists(ckpt):
        print(f"skip_eval={name}_seed{seed}_no_checkpoint")
        return False
    metrics = os.path.join(out, "eval_test", "metrics.json")
    if os.path.exists(metrics) and not force:
        print(f"skip_eval={name}_seed{seed}_metrics_exist")
        return True
    cfg = os.path.join(CONFIG_DIR, f"{name}.yaml")
    return run([sys.executable, "-m", "src.utils.evaluate",
                "--config", cfg, "--checkpoint", ckpt], log_path)


def object_eval_one(name, seed, force, log_path):
    out = run_dir(name, seed)
    ckpt = os.path.join(out, "best.pt")
    if not os.path.exists(ckpt):
        return False
    target = os.path.join(out, "object_test", "object_metrics.json")
    if os.path.exists(target) and not force:
        print(f"skip_object_eval={name}_seed{seed}_exists")
        return True
    cfg = os.path.join(CONFIG_DIR, f"{name}.yaml")
    return run([sys.executable, "-m", "src.utils.object_eval",
                "--config", cfg, "--checkpoint", ckpt], log_path)


def stage_c_cross_eval(force, log_path):
    """Score each label arm's checkpoint against both references."""
    pairs = [
        ("supervised_final_labels", "supervised_final_labels", "trainFINAL_evalFINAL"),
        ("supervised_final_labels", "supervised_only", "trainFINAL_evalMONO"),
        ("supervised_only", "supervised_final_labels", "trainMONO_evalFINAL"),
        ("supervised_only", "supervised_only", "trainMONO_evalMONO"),
    ]
    ok = True
    for ckpt_name, cfg_name, tag in pairs:
        ckpt = os.path.join(run_dir(ckpt_name, 0), "best.pt")
        if not os.path.exists(ckpt):
            print(f"skip_crosseval={tag}_missing={ckpt}")
            ok = False
            continue
        out = os.path.join(RUNS_DIR, "stageC", tag)
        if os.path.exists(os.path.join(out, "metrics.json")) and not force:
            print(f"skip_crosseval={tag}_exists")
            continue
        cfg = os.path.join(CONFIG_DIR, f"{cfg_name}.yaml")
        ok &= run([sys.executable, "-m", "src.utils.evaluate",
                   "--config", cfg, "--checkpoint", ckpt, "--out", out], log_path)
    return ok


def phase5(headline, seed, years, months, stride, force, log_path):
    cfg = os.path.join(CONFIG_DIR, f"{headline}.yaml")
    ckpt = os.path.join(run_dir(headline, seed), "best.pt")
    if not os.path.exists(ckpt):
        print(f"abort_phase5_missing={ckpt}")
        return False
    pred_dir = os.path.join(DATA_ROOT, PREDICTIONS_SUBDIR)
    phase5_dir = os.path.join(DATA_ROOT, PHASE5_SUBDIR)
    patches = os.path.join(DATA_ROOT, "phase3", "patches.csv")
    labels = os.path.join(DATA_ROOT, "labels_monotonic")

    cmd = [sys.executable, "-m", "src.utils.infer_full_roi",
           "--config", cfg, "--checkpoint", ckpt,
           "--years"] + [str(y) for y in years] + \
          ["--stride", str(stride), "--out", pred_dir]
    if months:
        cmd += ["--months"] + [str(m) for m in months]
    ok = run(cmd, log_path)

    for label_dir, out_name in ((labels, "clusters_labels"), (pred_dir, "clusters_predictions")):
        ok &= run([sys.executable, os.path.join(PHASE5_DIR, "construction_clusters.py"),
                   "--label-dir", label_dir, "--patches", patches,
                   "--out-dir", os.path.join(phase5_dir, out_name)], log_path)

    ok &= run([sys.executable, os.path.join(PHASE5_DIR, "sample_validation_points.py"),
               "--pred-dir", pred_dir, "--patches", patches,
               "--year-1", "2019", "--year-2", "2023",
               "--out-dir", os.path.join(phase5_dir, "validation")], log_path)

    ok &= run([sys.executable, os.path.join(PHASE5_DIR, "make_thesis_figures.py"),
               "--runs-dir", RUNS_DIR,
               "--prevalence-csv", os.path.join(DATA_ROOT, "phase3", "stability_monotonic", "class_prevalence.csv"),
               "--cluster-csv", os.path.join(phase5_dir, "clusters_labels", "cluster_bins.csv"),
               "--out", "figures"], log_path)
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", type=int, nargs="+", default=[1])
    parser.add_argument("--phase5", action="store_true")
    parser.add_argument("--cross-eval", action="store_true")
    parser.add_argument("--headline", default="supervised_only")
    parser.add_argument("--headline-seed", type=int, default=0)
    parser.add_argument("--years", type=int, nargs="+",
                        default=[2018, 2019, 2020, 2021, 2022, 2023])
    parser.add_argument("--months", type=int, nargs="+", default=None)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--log", default="run_all.log")
    args = parser.parse_args()

    plan = []
    for tier in sorted(args.tier):
        if tier not in TIERS:
            print(f"unknown_tier={tier}")
            sys.exit(1)
        print(f"tier={tier}_note={TIER_NOTES[tier]}")
        plan += TIERS[tier]

    print(f"runs_planned={len(plan)}")
    for name, seed in plan:
        exists = os.path.exists(os.path.join(run_dir(name, seed), "best.pt"))
        print(f"plan={name}_seed{seed}_already_trained={exists}")
    if args.dry_run:
        print("dry_run_only")
        return

    os.makedirs(RUNS_DIR, exist_ok=True)
    failures = []
    for name, seed in plan:
        if not train_one(name, seed, args.force, args.log):
            failures.append(f"train:{name}_seed{seed}")
            continue
        if not evaluate_one(name, seed, args.force, args.log):
            failures.append(f"eval:{name}_seed{seed}")
        if name in ("supervised_only", "proposed_extra"):
            object_eval_one(name, seed, args.force, args.log)

    if args.cross_eval:
        if not stage_c_cross_eval(args.force, args.log):
            failures.append("cross_eval")

    if args.phase5:
        if not phase5(args.headline, args.headline_seed, args.years,
                      args.months, args.stride, args.force, args.log):
            failures.append("phase5")

    print(f"failures={len(failures)}")
    if failures:
        print(f"failed_list={failures}")
        sys.exit(1)
    print("run_all_ok")


if __name__ == "__main__":
    main()
