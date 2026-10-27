import argparse
import json
import os
import sys
import pandas as pd
import yaml

from src.training.config import load_config

ROOT_DEFAULT = "../../data"
CONFIG_DIR_DEFAULT = "../../src/configs"

EXPECTED_PATCHES = {"total": 3785, "train": 3508, "val": 150, "test": 127, "blocks": 133}
EXPECTED_BLOCKS_RETAINED = 135
EXPECTED_CLASS2_SUM = 40835
EXPECTED_LABEL_STATS_ROWS = 22710
EXPECTED_VALIDITY_ROWS = 772140
EXPECTED_NORM = {"VV_asc": -9.110, "VH_asc": -16.056, "VV_desc": -8.870, "VH_desc": -15.865,
                 "NDVI": 0.337, "MNDWI": -0.168, "NDBI": -0.145, "ENDISI": -0.361}
NORM_TOLERANCE = 0.002
SUPERVISED_YEARS = [2018, 2019, 2020, 2021, 2022, 2023]

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name} {detail}")
    return ok


def check_patches(root):
    path = os.path.join(root, "phase3", "patches.csv")
    if not os.path.exists(path):
        return check("patches.csv_exists", False, path)
    df = pd.read_csv(path, dtype={"patch_id": str})
    counts = df["split"].value_counts().to_dict()
    ok = (
        len(df) == EXPECTED_PATCHES["total"]
        and counts.get("train") == EXPECTED_PATCHES["train"]
        and counts.get("val") == EXPECTED_PATCHES["val"]
        and counts.get("test") == EXPECTED_PATCHES["test"]
        and df["block_id"].nunique() == EXPECTED_PATCHES["blocks"]
    )
    detail = (
        f"total={len(df)} train={counts.get('train')} val={counts.get('val')} "
        f"test={counts.get('test')} blocks={df['block_id'].nunique()} "
        f"expected={EXPECTED_PATCHES}"
    )
    return check("patches.csv_signature", ok, detail)


def check_block_splits(root):
    path = os.path.join(root, "phase3", "block_splits.csv")
    if not os.path.exists(path):
        return check("block_splits.csv_exists", False, path)
    with open(path) as f:
        header = f.readline().strip()
    df = pd.read_csv(path, comment="#")
    retained = df[df["split"] != "dropped"]
    ok_seed = "seed=20260912" in header
    ok = (
        ok_seed
        and len(retained) == EXPECTED_BLOCKS_RETAINED
        and int(retained["class2_px"].sum()) == EXPECTED_CLASS2_SUM
    )
    detail = (
        f"retained={len(retained)} class2_sum={int(retained['class2_px'].sum())} "
        f"seed_in_header={ok_seed}"
    )
    return check("block_splits.csv_signature", ok, detail)


def check_split_consistency(root):
    pat_path = os.path.join(root, "phase3", "patches.csv")
    blk_path = os.path.join(root, "phase3", "block_splits.csv")
    if not (os.path.exists(pat_path) and os.path.exists(blk_path)):
        return check("split_consistency", False, "inputs_missing")
    pat = pd.read_csv(pat_path, dtype={"patch_id": str})
    blk = pd.read_csv(blk_path, comment="#")
    j = pat.merge(blk[["block_id", "split"]], on="block_id", suffixes=("_pat", "_blk"))
    bad = int((j["split_pat"] != j["split_blk"]).sum())
    ok = len(j) == len(pat) and bad == 0
    return check("split_consistency", ok, f"joined={len(j)}of{len(pat)} mismatches={bad}")


def check_label_stats(root):
    path = os.path.join(root, "phase3", "patch_label_stats.csv")
    if not os.path.exists(path):
        return check("patch_label_stats.csv_exists", False, path)
    n = len(pd.read_csv(path, dtype={"patch_id": str}))
    ok = n == EXPECTED_LABEL_STATS_ROWS
    return check("patch_label_stats.csv_rows", ok, f"rows={n} expected={EXPECTED_LABEL_STATS_ROWS}")


def check_validity(root):
    path = os.path.join(root, "phase3", "patch_month_validity.csv")
    if not os.path.exists(path):
        return check("patch_month_validity.csv_exists", False, path)
    with open(path) as f:
        n = sum(1 for _ in f) - 1
    ok = n == EXPECTED_VALIDITY_ROWS
    detail = f"rows={n} expected={EXPECTED_VALIDITY_ROWS}"
    if n > EXPECTED_VALIDITY_ROWS:
        detail += " LARGER_means_tile_patches_was_rerun_and_the_patch_set_may_have_changed"
    return check("patch_month_validity.csv_rows", ok, detail)


def check_norm_stats(root, cfg):
    path = os.path.join(root, "phase3", "norm_stats.json")
    if not os.path.exists(path):
        return check("norm_stats.json_exists", False, path)
    with open(path) as f:
        norm = json.load(f)
    ok = True
    bad = []
    for modality in ("s1", "s2"):
        if modality not in norm:
            ok = False
            bad.append(f"missing_{modality}")
            continue
        configured = list(cfg["data"][f"{modality}_bands"])
        if norm[modality]["bands"] != configured:
            ok = False
            bad.append(f"band_order_{modality}_file={norm[modality]['bands']}_config={configured}")
        for band, mean in norm[modality]["stats"].items():
            if band in EXPECTED_NORM:
                delta = abs(float(mean["mean"]) - EXPECTED_NORM[band])
                if delta > NORM_TOLERANCE:
                    ok = False
                    bad.append(f"{band}_mean={mean['mean']}_expected={EXPECTED_NORM[band]}")
    return check("norm_stats.json_signature", ok, ";".join(bad) if bad else "all_bands_match")


def check_rasters(root, cfg):
    ok_all = True
    for name, subdir, expected in (
        ("labels_monotonic", "labels_monotonic", 6),
        ("final_labels", "final_labels", 6),
    ):
        path = os.path.join(root, subdir)
        files = sorted(f for f in os.listdir(path)) if os.path.isdir(path) else []
        missing = [y for y in SUPERVISED_YEARS if f"label_{y}.tif" not in files]
        ok = os.path.isdir(path) and not missing
        ok_all &= check(f"rasters_{name}", ok, f"found={len(files)} missing_years={missing}")

    s1_dir = os.path.join(root, cfg["paths"]["s1_dir"])
    s2_dir = os.path.join(root, cfg["paths"]["s2_dir"])
    n_s1 = len([f for f in os.listdir(s1_dir) if f.endswith(".tif")]) if os.path.isdir(s1_dir) else 0
    n_s2 = len([f for f in os.listdir(s2_dir) if f.endswith(".tif")]) if os.path.isdir(s2_dir) else 0
    ok_all &= check("rasters_s1_stacked", n_s1 >= 72, f"count={n_s1} minimum=72")
    ok_all &= check("rasters_s2_indices", n_s2 >= 60, f"count={n_s2} minimum=60")

    month = cfg["data"]["label_month"]
    missing = []
    for year in SUPERVISED_YEARS:
        s1 = os.path.join(s1_dir, cfg["filenames"]["s1"].format(year=year, month=month))
        s2 = os.path.join(s2_dir, cfg["filenames"]["s2"].format(year=year, month=month))
        if not os.path.exists(s1):
            missing.append(os.path.basename(s1))
        if not os.path.exists(s2):
            missing.append(os.path.basename(s2))
    ok_all &= check("rasters_december_complete", not missing, f"missing={missing}")
    return ok_all


def check_configs(config_dir):
    sys.path.insert(0, os.getcwd())
    ok_all = True
    files = sorted(f for f in os.listdir(config_dir) if f.endswith(".yaml") and f != "base.yaml")
    for name in files:
        path = os.path.join(config_dir, name)
        try:
            cfg = load_config(path)
        except Exception as exc:
            ok_all &= check(f"config_{name}", False, f"load_failed={exc}")
            continue
        widths = cfg["model"]["widths"]
        dw = cfg["model"]["decoder_width"]
        invariant = dw == widths[0]
        detail = f"widths={widths} decoder_width={dw} lambda={cfg['loss']['lambda_consistency']}"
        if not invariant:
            detail += " DECODER_WIDTH_MUST_EQUAL_WIDTHS[0]"
        ok_all &= check(f"config_{name}", invariant, detail)
    return ok_all


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=ROOT_DEFAULT)
    parser.add_argument("--configs", default=CONFIG_DIR_DEFAULT)
    parser.add_argument("--base", default=None)
    args = parser.parse_args()

    base_path = args.base or os.path.join(args.configs, "base.yaml")
    with open(base_path) as f:
        cfg = yaml.safe_load(f)

    print(f"root={args.root} configs={args.configs}")

    check_patches(args.root)
    check_block_splits(args.root)
    check_split_consistency(args.root)
    check_label_stats(args.root)
    check_validity(args.root)
    check_norm_stats(args.root, cfg)
    check_rasters(args.root, cfg)
    check_configs(args.configs)

    failed = [n for n, ok, _ in results if not ok]
    print(f"checks={len(results)} passed={len(results) - len(failed)} failed={len(failed)}")
    if failed:
        print(f"failed_list={failed}")
        sys.exit(1)
    print("preflight_ok")


if __name__ == "__main__":
    main()
