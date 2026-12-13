#!/usr/bin/env python3
"""One seed-0 PatchCore Baseline/Proposed run from public code and local data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import importlib.metadata
import json
import os
import platform
import random
import sys
import traceback
from pathlib import Path
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_SRC = ROOT / "src"
ISOLATED_PATCHCORE = ROOT / ".local" / "patchcore"
if str(PUBLIC_SRC) not in sys.path:
    sys.path.insert(0, str(PUBLIC_SRC))
PATCHCORE_COMMIT = "fcaa92f124fb1ad74a7acf56726decd4b27cbcad"
PATCHCORE_PACKAGE_SHA256 = "47f672bb0600e39f9a510ca699d9779f59c039b5580d70a0d56dc8d43cb47f8d"
PATCHCORE_PACKAGE_FILES = (
    "VERSION", "__init__.py", "backbones.py", "common.py",
    "datasets/__init__.py", "datasets/mvtec.py", "metrics.py",
    "networks/__init__.py", "patchcore.py", "py.typed", "sampler.py", "utils.py",
)
DATASETS = ("MIIC_AD", "GTanoIC_AD", "Real-IAD")
METRICS = ("pixel_ap", "pixel_f1", "pixel_precision", "pixel_recall", "pixel_fn_rate")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def patchcore_package_sha256(package_dir: Path) -> str | None:
    """Hash the tracked package files from the pinned clean Git commit."""
    digest = hashlib.sha256()
    for relative in PATCHCORE_PACKAGE_FILES:
        path = package_dir / relative
        if not path.is_file():
            return None
        data = path.read_bytes()
        digest.update(relative.encode("utf-8") + b"\0" + len(data).to_bytes(8, "big") + data)
    return digest.hexdigest()


def check_split(dataset: str, data_root: Path) -> tuple[dict, Path]:
    path = ROOT / "configs" / "splits" / f"{dataset}_seed_0.json"
    split = json.loads(path.read_text(encoding="utf-8"))
    if (split.get("schema") != "lllvw-normal-holdout-v2" or
            split.get("protocol_id") != "normal_holdout_train80_test20_v2" or
            split.get("seed") != 0 or
            split.get("dataset") != ("Real_IAD_Variety_effect_transistor_AD"
                                     if dataset == "Real-IAD" else dataset)):
        raise ValueError("the requested original seed-0 split is invalid")
    populations = (
        ("train_normal_ids", "train_normal_count"),
        ("test_normal_ids", "test_normal_count"),
        ("test_anomaly_ids", "anomaly_test_count"),
        ("test_anomaly_gt_ids", "anomaly_test_count"),
    )
    used = set()
    for key, count in populations:
        ids = split[key]
        if len(ids) != split[count] or len(ids) != len(set(ids)):
            raise ValueError(f"invalid split population: {key}")
        for item in ids:
            relative = Path(item)
            if relative.is_absolute() or ".." in relative.parts or not item:
                raise ValueError(f"unsafe split path: {item}")
            if not (data_root / relative).is_file():
                raise FileNotFoundError(data_root / relative)
            if key != "test_anomaly_gt_ids":
                if item in used:
                    raise ValueError(f"duplicate image across split populations: {item}")
                used.add(item)
    if split["normal_pool_count"] != split["train_normal_count"] + split["test_normal_count"]:
        raise ValueError("normal 80:20 split count mismatch")
    return split, path


def check_patchcore_installation() -> dict:
    isolated_source = ISOLATED_PATCHCORE / "src"
    if (isolated_source / "patchcore" / "__init__.py").is_file():
        isolated_path = isolated_source
    else:
        isolated_path = ISOLATED_PATCHCORE
    if isolated_path.is_dir() and str(isolated_path) not in sys.path:
        sys.path.insert(0, str(isolated_path))
    spec = importlib.util.find_spec("patchcore")
    if spec is None or spec.origin is None:
        raise RuntimeError(
            "PatchCore is not installed or importable in patchcore_gpu. "
            "Install the pinned source in .local/patchcore as described in README"
        )
    module_path = Path(spec.origin).resolve()
    source_sha256 = patchcore_package_sha256(module_path.parent)
    if (isolated_source.resolve() in module_path.parents and
            source_sha256 == PATCHCORE_PACKAGE_SHA256):
        return {"distribution_version": None, "source_url": "verified_source_snapshot",
                "commit": PATCHCORE_COMMIT, "module_file": str(module_path),
                "package_sha256": source_sha256, "metadata_present": False}
    try:
        distribution = importlib.metadata.distribution("patchcore")
    except importlib.metadata.PackageNotFoundError as exc:
        if source_sha256 == PATCHCORE_PACKAGE_SHA256:
            return {"distribution_version": None, "source_url": "verified_source_snapshot",
                    "commit": PATCHCORE_COMMIT, "module_file": str(module_path),
                    "package_sha256": source_sha256, "metadata_present": False}
        raise RuntimeError(
            f"PatchCore source is importable at {module_path}, but package metadata is absent "
            "and its files do not match the pinned official commit. See README for the "
            "isolated clean-source install"
        ) from exc
    distribution_root = Path(distribution.locate_file("")).resolve()
    if distribution_root not in module_path.parents:
        raise RuntimeError(
            f"PatchCore module/metadata mismatch: module={module_path}, "
            f"metadata_root={distribution_root}"
        )
    direct_url = distribution.read_text("direct_url.json")
    provenance = json.loads(direct_url) if direct_url else {}
    vcs = provenance.get("vcs_info", {})
    source_url = provenance.get("url", "").rstrip("/")
    official_source = source_url in (
            "https://github.com/amazon-research/patchcore-inspection",
            "https://github.com/amazon-research/patchcore-inspection.git",
            "https://github.com/amazon-science/patchcore-inspection",
            "https://github.com/amazon-science/patchcore-inspection.git")
    local_git_source = urlparse(source_url).scheme == "file"
    pinned_vcs = (vcs.get("vcs") == "git" and vcs.get("commit_id") == PATCHCORE_COMMIT and
                  (official_source or local_git_source))
    if not pinned_vcs and source_sha256 == PATCHCORE_PACKAGE_SHA256:
        return {"distribution_version": distribution.version,
                "source_url": "verified_source_snapshot", "commit": PATCHCORE_COMMIT,
                "module_file": str(module_path), "package_sha256": source_sha256,
                "metadata_present": True}
    if not pinned_vcs:
        raise RuntimeError(
            f"PatchCore is importable at {module_path}, but its metadata does not identify "
            "the pinned Git commit and its package files differ from that commit. "
            "Install the clean source in .local/patchcore as described in README"
        )
    return {"distribution_version": distribution.version, "source_url": provenance["url"],
            "commit": vcs["commit_id"], "module_file": str(module_path),
            "package_sha256": source_sha256, "metadata_present": True}


def image_dataset(ids, data_root, transform):
    import torch
    from PIL import Image

    class Images(torch.utils.data.Dataset):
        def __len__(self):
            return len(ids)

        def __getitem__(self, index):
            with Image.open(data_root / ids[index]) as image:
                return transform(image.convert("RGB"))

    return Images()


def mask_for_image(split, data_root, index, shape):
    import cv2
    import numpy as np

    normal_count = len(split["test_normal_ids"])
    if index < normal_count:
        return np.zeros(shape, dtype=np.uint8)
    mask_id = split["test_anomaly_gt_ids"][index - normal_count]
    mask = cv2.imread(str(data_root / mask_id), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"cannot decode GT mask: {mask_id}")
    if mask.shape != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return (mask > 0).astype(np.uint8)


def evaluate(args, split, split_path, output_dir):
    import cv2
    import faiss
    import numpy as np
    import torch
    from torchvision import transforms

    from low_variance_channel_reweighting import build_vector_statistics
    from low_variance_channel_reweighting.adapters import (
        patchcore_score, restore_patchcore_pixel_maps,
    )
    from low_variance_channel_reweighting.evaluation.exact_pixel_metrics import (
        ExactPixelMetricAccumulator,
    )
    from patchcore import backbones, common, patchcore, sampler

    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.gpu):
        raise RuntimeError("the selected physical GPU must be set before importing PyTorch")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(f"physical GPU {args.gpu} is unavailable; CPU fallback is disabled")
    device = torch.device("cuda:0")
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark = False
    transform = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(256), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    train = image_dataset(split["train_normal_ids"], args.data_root, transform)
    test_ids = split["test_normal_ids"] + split["test_anomaly_ids"]
    test = image_dataset(test_ids, args.data_root, transform)
    backbone = backbones.load("wideresnet50")
    if backbones._BACKBONES["wideresnet50"] != "models.wide_resnet50_2(pretrained=True)":
        raise RuntimeError("PatchCore pretrained backbone policy changed")
    backbone.name = "wideresnet50"
    coreset = sampler.ApproximateGreedyCoresetSampler(0.00002, torch.device("cpu"))
    model = patchcore.PatchCore(device)
    model.load(
        backbone=backbone, layers_to_extract_from=["layer2", "layer3"], device=device,
        input_shape=(3, 256, 256), pretrain_embed_dimension=1024,
        target_embed_dimension=512, patchsize=3, patchstride=1,
        anomaly_score_num_nn=1, featuresampler=coreset,
        nn_method=common.FaissNN(on_gpu=False, num_workers=4),
    )
    if (model.anomaly_segmentor.target_size != (256, 256) or
            model.anomaly_segmentor.smoothing != 4):
        raise RuntimeError("native PatchCore resize/smoothing contract changed")
    model.forward_modules.eval()

    train_path = output_dir / "_train_features_memmap.npy"
    storage = None
    try:
        train_loader = torch.utils.data.DataLoader(
            train, batch_size=args.feature_batch_size, shuffle=False, num_workers=0)
        cursor = patch_count = dimension = None
        for images in train_loader:
            with torch.inference_mode():
                features = np.asarray(model._embed(images.to(device)), dtype=np.float32)
            batch = len(images)
            if features.ndim != 2 or len(features) % batch:
                raise ValueError("invalid PatchCore train embedding shape")
            current_patches = len(features) // batch
            if storage is None:
                patch_count, dimension = current_patches, features.shape[1]
                storage = np.lib.format.open_memmap(
                    train_path, mode="w+", dtype=np.float32,
                    shape=(len(train) * patch_count, dimension))
                cursor = 0
            if current_patches != patch_count or features.shape[1] != dimension:
                raise ValueError("train patch grid or feature dimension changed")
            storage[cursor:cursor + len(features)] = features
            cursor += len(features)
        if storage is None or cursor != len(storage) or dimension != 512:
            raise RuntimeError("incomplete PatchCore training features")
        storage.flush()
        bank = np.ascontiguousarray(coreset.run(storage), dtype=np.float32)
    finally:
        if storage is not None:
            storage.flush()
            handle = getattr(storage, "_mmap", None)
            if handle is not None:
                handle.close()
        train_path.unlink(missing_ok=True)
    if bank.ndim != 2 or bank.shape[1] != 512 or not np.isfinite(bank).all():
        raise RuntimeError("invalid selected normal Memory Bank")
    model.anomaly_scorer.fit(detection_features=[bank])
    search_index = model.anomaly_scorer.nn_method.search_index
    if (not isinstance(search_index, faiss.IndexFlatL2) or
            search_index.metric_type != faiss.METRIC_L2 or
            search_index.ntotal != len(bank)):
        raise RuntimeError("PatchCore must use exact k=1 FAISS squared L2")
    memory = torch.from_numpy(bank)
    statistics = build_vector_statistics(memory)
    if statistics.selected_count != 128:
        raise RuntimeError("PatchCore must select 128 of 512 channels")

    baseline_work = output_dir / "metric_work_baseline"
    proposed_work = output_dir / "metric_work_proposed"
    seen = 0
    with (ExactPixelMetricAccumulator(baseline_work, args.evaluation_batch_size)
          as baseline_accumulator,
          ExactPixelMetricAccumulator(proposed_work, args.evaluation_batch_size)
          as proposed_accumulator):
        test_loader = torch.utils.data.DataLoader(
            test, batch_size=args.evaluation_batch_size, shuffle=False, num_workers=0)
        for images in test_loader:
            with torch.inference_mode():
                features, patch_shapes = model._embed(
                    images.to(device), provide_patch_shapes=True)
            features = np.ascontiguousarray(np.asarray(features), dtype=np.float32)
            base_values, distances, indices = model.anomaly_scorer.predict([features])
            if (distances.shape != (len(features), 1) or
                    indices.shape != distances.shape or
                    not np.array_equal(base_values, distances[:, 0])):
                raise RuntimeError("native k=1 score/index contract changed")
            grid = tuple(map(int, patch_shapes[0]))
            if len(features) != len(images) * grid[0] * grid[1]:
                raise RuntimeError("test feature and patch grid differ")
            query = torch.from_numpy(features)
            base = torch.from_numpy(np.ascontiguousarray(base_values, dtype=np.float32))
            base_before = base.clone()
            nn_index = torch.from_numpy(indices[:, 0].astype(np.int64, copy=False))
            nn_before = nn_index.clone()
            proposed = patchcore_score(
                base, query, statistics, normal_memory=memory, nn_index=nn_index,
                rtol=1e-5, atol=1e-5,
            )
            if not torch.equal(base, base_before) or not torch.equal(nn_index, nn_before):
                raise RuntimeError("Proposed modified the native Baseline score or NN result")
            baseline_maps = restore_patchcore_pixel_maps(
                base, batch_size=len(images), patch_shape=grid,
                native_segmentor=model.anomaly_segmentor)
            proposed_maps = restore_patchcore_pixel_maps(
                proposed, batch_size=len(images), patch_shape=grid,
                native_segmentor=model.anomaly_segmentor)
            for local, (baseline_map, proposed_map) in enumerate(
                    zip(baseline_maps, proposed_maps)):
                truth = mask_for_image(split, args.data_root, seen + local, (256, 256))
                baseline_accumulator.append(np.asarray(baseline_map, dtype=np.float32), truth)
                proposed_accumulator.append(np.asarray(proposed_map, dtype=np.float32), truth)
            seen += len(images)
            print(f"{args.dataset}: {seen}/{len(test)} test images", flush=True)
        if seen != len(test):
            raise RuntimeError("incomplete test population")
        baseline_metrics, baseline_detail = baseline_accumulator.finalize()
        proposed_metrics, proposed_detail = proposed_accumulator.finalize()

    rows = []
    for method, values in (("Baseline", baseline_metrics), ("Proposed", proposed_metrics)):
        if set(values) != set(METRICS):
            raise RuntimeError("unexpected pixel evaluation metrics")
        rows.append({"Dataset": args.dataset, "Method": method,
                     "Pixel AP": values["pixel_ap"], "F1": values["pixel_f1"],
                     "Precision": values["pixel_precision"],
                     "Recall": values["pixel_recall"], "FNR": values["pixel_fn_rate"]})
    metadata = {
        "dataset": args.dataset, "dataset_root": str(args.data_root), "seed": 0,
        "split_protocol": split["protocol_id"], "split_id": split["split_id"],
        "split_sha256": sha256(split_path), "source_split_sha256": split["source_manifest_sha256"],
        "train_images": len(train), "test_images": len(test),
        "gpu_physical_index": args.gpu, "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "torch_device": str(device), "gpu_name": torch.cuda.get_device_name(device),
        "feature_batch_size": args.feature_batch_size,
        "evaluation_batch_size": args.evaluation_batch_size,
        "python": sys.version.split()[0], "torch": torch.__version__,
        "platform": platform.platform(), "torch_cuda": torch.version.cuda,
        "numpy": np.__version__, "opencv": cv2.__version__,
        "torchvision": importlib.metadata.version("torchvision"),
        "faiss": getattr(faiss, "__version__", "unknown"),
        "patchcore": check_patchcore_installation(),
        "memory_rows": len(bank), "memory_dimension": bank.shape[1],
        "memory_sha256": hashlib.sha256(bank.tobytes()).hexdigest(),
        "coreset_fraction": 0.00002, "coreset_device": "cpu", "faiss_device": "cpu",
        "backbone": "wideresnet50 ImageNet1K_V1", "layers": ["layer2", "layer3"],
        "patchsize": 3, "pretrain_embed_dimension": 1024, "target_embed_dimension": 512,
        "nn": "fixed_exact_faiss_IndexFlatL2_k1_squared_l2",
        "proposal": "public low_variance_channel_reweighting.adapters.patchcore_score",
        "selected_ratio": 0.25, "epsilon": 1e-12,
        "native_l2_validation": {"rtol": 1e-5, "atol": 1e-5},
        "postprocessing": "native bilinear 256 align_corners=False then Gaussian sigma=4",
        "ground_truth": "OpenCV grayscale; nearest-neighbor resize; nonzero is defect",
        "threshold_policy": "test-set F1 maximum separately; lowest exact tie; score >= threshold",
        "baseline_threshold": baseline_detail["threshold"],
        "proposed_threshold": proposed_detail["threshold"],
        "source_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in (
            ROOT / "scripts/evaluate_patchcore.py",
            ROOT / "scripts/run_evaluation.py",
            ROOT / "src/low_variance_channel_reweighting/weighting.py",
            ROOT / "src/low_variance_channel_reweighting/scoring.py",
            ROOT / "src/low_variance_channel_reweighting/adapters/patchcore.py",
            ROOT / "src/low_variance_channel_reweighting/evaluation/exact_pixel_metrics.py")},
    }
    return rows, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--data-root", type=Path,
                        help="root of this dataset containing train/, test/, and ground_truth/")
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results")
    parser.add_argument("--feature-batch-size", type=int, default=64)
    parser.add_argument("--evaluation-batch-size", type=int, default=64)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--check-installation", action="store_true",
                        help="check PatchCore import and pinned source without CUDA or inference")
    args = parser.parse_args()
    if args.check_installation:
        source = check_patchcore_installation()
        from patchcore import backbones, common, patchcore, sampler
        print(json.dumps({"status": "PATCHCORE_READY", "patchcore": source,
                          "imports": [module.__name__ for module in
                                      (backbones, common, patchcore, sampler)]}, indent=2))
        return
    if args.dataset is None or args.data_root is None:
        parser.error("--dataset and --data-root are required for dataset evaluation")
    if args.gpu < 0 or args.feature_batch_size < 1 or args.evaluation_batch_size < 1:
        parser.error("GPU index must be nonnegative and batch sizes must be positive")
    args.data_root = args.data_root.expanduser().resolve(strict=True)
    split, split_path = check_split(args.dataset, args.data_root)
    if args.check_only:
        print(json.dumps({"status": "DATA_READY", "dataset": args.dataset,
                          "split_id": split["split_id"],
                          "test_images": split["test_normal_count"] + split["anomaly_test_count"]}))
        return
    patchcore_source = check_patchcore_installation()
    output_dir = args.output_root.expanduser().resolve() / args.dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    protected = ("result.json", "failure.json", "metrics.csv", "config.json",
                 "_train_features_memmap.npy", "metric_work_baseline", "metric_work_proposed")
    if any((output_dir / name).exists() for name in protected):
        raise FileExistsError(f"existing evaluation artifacts in {output_dir}; refusing to overwrite")
    try:
        rows, metadata = evaluate(args, split, split_path, output_dir)
        if metadata["patchcore"] != patchcore_source:
            raise RuntimeError("PatchCore installation changed during evaluation")
        with (output_dir / "metrics.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=("Dataset", "Method", "Pixel AP", "F1",
                                                       "Precision", "Recall", "FNR"))
            writer.writeheader()
            writer.writerows(rows)
        (output_dir / "config.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (output_dir / "result.json").write_text(
            json.dumps({"status": "PASS", "rows": rows, "metadata": metadata},
                       indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"status": "PASS", "output": str(output_dir)}), flush=True)
    except BaseException:
        (output_dir / "failure.json").write_text(
            json.dumps({"status": "FAIL", "error": traceback.format_exc()}, indent=2) + "\n",
            encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
