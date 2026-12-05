
"""
LightShift-AD
成员四：Gamma 光照增强首轮探索实验

B1: 原始特征库对照
A1: 光照增强合并库
A3: 原始子库消融
A4: 受控异常分数修正
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import baseline as b


# ==========================================
# 1. Gamma 光照增强
# ==========================================

def gamma_image(img, gamma):
    """
    gamma < 1: 图像变亮
    gamma = 1: 原始图像
    gamma > 1: 图像变暗
    """

    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be positive")

    lut = [
        round(255 * (i / 255) ** gamma)
        for i in range(256)
    ]

    return img.convert("RGB").point(lut * 3)


# ==========================================
# 2. 提取候选正常特征
# ==========================================

def pool(model, paths, cap, gamma, args, device):

    rng = torch.Generator().manual_seed(42)

    per = math.ceil(cap / len(paths))

    pieces = []

    model.train()

    for start in range(0, len(paths), args.batch):

        images = [
            b.TRANSFORM(
                gamma_image(b.read_image(p), gamma)
            )
            for p in paths[start:start + args.batch]
        ]

        x = torch.stack(images).to(device)

        emb = model(x).reshape(
            len(x),
            -1,
            model.embedding_store[-1].shape[-1]
        )

        model.embedding_store.clear()

        idx = torch.stack([
            torch.randperm(
                emb.shape[1],
                generator=rng
            )[:per]
            for _ in x
        ]).to(device)

        selected = emb[
            torch.arange(
                len(x),
                device=device
            )[:, None],
            idx
        ].flatten(0, 1)

        pieces.append(selected)

        processed = min(
            start + args.batch,
            len(paths)
        )

        if processed % 64 == 0 or processed == len(paths):
            print(
                f"Gamma={gamma}: "
                f"{processed}/{len(paths)} images",
                flush=True
            )

    p = torch.cat(pieces)

    if len(p) > cap:
        indices = torch.randperm(
            len(p),
            generator=rng
        )[:cap].to(device)

        p = p[indices]

    return p


# ==========================================
# 3. 构建固定大小的正常特征库
# ==========================================

def bank(model, p, size):

    if len(p) < size:
        raise ValueError("Insufficient candidates")

    np.random.seed(42)
    torch.manual_seed(42)

    model.embedding_store.clear()
    model.embedding_store.append(p)

    model.subsample_embedding(
        (size + 0.01) / len(p)
    )

    result = model.memory_bank.detach().clone()

    model.embedding_store.clear()

    assert len(result) == size

    print(
        f"Memory bank completed: {len(result)}",
        flush=True
    )

    return result


# ==========================================
# 4. 最近邻距离计算
# ==========================================

def distance(embedding, bank):

    return torch.cdist(
        embedding,
        bank
    ).amin(dim=-1)


# ==========================================
# 5. 四组实验的异常分数计算
# ==========================================

def score_maps(model, paths, banks, args, device):

    out = {
        "B1": [],
        "A3": [],
        "A1": [],
        "A4": []
    }

    model.eval()

    processed = 0

    for x in b.batches(paths, args.batch, device):

        features = model.feature_extractor(x)

        features = {
            k: model.feature_pooler(v)
            for k, v in features.items()
        }

        emb = model.generate_embedding(features)

        n, c, h, w = emb.shape

        e = emb.permute(
            0, 2, 3, 1
        ).reshape(n, h * w, c)

        # B1: 原始完整特征库距离
        d = distance(e, banks[0])

        # 原始子库距离
        d0 = distance(e, banks[1])

        # Gamma 增强子库距离
        da = distance(e, banks[2])

        # A1: 合并特征库距离
        merged = torch.minimum(d0, da)

        # A4: 受控异常分数修正
        # lambda = 0.5
        controlled = (d0 + merged) / 2

        values = [
            d,
            d0,
            merged,
            controlled
        ]

        for key, val in zip(out, values):

            out[key].append(
                val.reshape(
                    n, h, w
                ).cpu().numpy()
            )

        processed += n

        print(
            f"Scoring: {processed}/{len(paths)}",
            flush=True
        )

    return {
        k: np.concatenate(v)
        for k, v in out.items()
    }


# ==========================================
# 6. 主实验程序
# ==========================================

@torch.no_grad()
def run(args):

    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device(args.device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    cat = args.root / args.category

    # 读取训练集
    train = sorted(
        (cat / "train/good").glob("*.png")
    )

    # 读取正常校准集
    val = sorted(
        (cat / "validation/good").glob("*.png")
    )

    # 读取公开测试集
    test = [
        p
        for cls in ["good", "bad"]
        for p in sorted(
            (cat / "test_public" / cls).glob("*.png")
        )
    ]

    if (
        not train
        or len(val) < 2
        or {p.parent.name for p in test}
        != {"good", "bad"}
    ):
        raise ValueError("Incomplete dataset")

    print("=" * 50)
    print("LightShift-AD Member 4 Experiment")
    print("=" * 50)

    print("Category:", args.category)
    print("Device:", device)
    print("Gamma:", args.gamma)
    print("Train:", len(train))
    print("Validation:", len(val))
    print("Test:", len(test))

    args.out.mkdir(
        parents=True,
        exist_ok=False
    )

    # ======================================
    # 保存光照增强前后对比图片
    # ======================================

    preview = Image.new(
        "RGB",
        (b.SIZE * 2, b.SIZE)
    )

    img = b.read_image(train[0])

    preview.paste(img, (0, 0))

    preview.paste(
        gamma_image(img, args.gamma),
        (b.SIZE, 0)
    )

    preview.save(
        args.out / "gamma_preview.png"
    )

    print("Gamma preview saved.")

    # ======================================
    # 加载与基线一致的特征提取模型
    # ======================================

    model = b.PatchcoreModel(
        layers=b.LAYERS.copy(),
        backbone=b.wide_resnet50_2(
            weights=b.WEIGHTS
        )
    ).to(device)

    # ======================================
    # B1: 原始1024条特征库
    # ======================================

    print("\nBuilding B1 memory bank...")

    t = time.perf_counter()

    p = pool(
        model,
        train,
        8192,
        1,
        args,
        device
    )

    full = bank(model, p, 1024)

    base_time = time.perf_counter() - t

    # ======================================
    # 构建原始子库和Gamma增强子库
    # 每个子库512条特征
    # ======================================

    print("\nBuilding dual memory banks...")

    t = time.perf_counter()

    p0 = pool(
        model,
        train,
        4096,
        1,
        args,
        device
    )

    pa = pool(
        model,
        train,
        4096,
        args.gamma,
        args,
        device
    )

    original = bank(model, p0, 512)

    enhanced = bank(model, pa, 512)

    dual_time = time.perf_counter() - t

    # 保存特征库

    torch.save(
        {
            "B1": full.cpu(),
            "original": original.cpu(),
            "enhanced": enhanced.cpu()
        },
        args.out / "banks.pt"
    )

    banks = (
        full,
        original,
        enhanced
    )

    # ======================================
    # 计算正常校准集和测试集异常分数
    # ======================================

    t = time.perf_counter()

    print("\nScoring validation images...")

    cal = score_maps(
        model,
        val,
        banks,
        args,
        device
    )

    print("\nScoring test images...")

    dev = score_maps(
        model,
        test,
        banks,
        args,
        device
    )

    masks = np.stack([
        b.read_mask(p, cat)
        for p in test
    ])

    summaries = {}

    # ======================================
    # 计算四组实验的评价指标
    # ======================================

    for key, maps in dev.items():

        print(f"\nEvaluating {key}...")

        folder = args.out / key

        folder.mkdir()

        # 使用正常校准集计算阈值
        # threshold = mean + 3 * std

        cs = cal[key].max(axis=(1, 2))

        threshold = float(
            cs.mean() + 3 * cs.std()
        )

        scores = maps.max(axis=(1, 2))

        rows = []

        for p, s, m in zip(
            test,
            scores,
            masks
        ):

            rows.append(
                dict(
                    path=p.relative_to(cat).as_posix(),

                    label=int(
                        p.parent.name == "bad"
                    ),

                    score=float(s),

                    predicted=int(
                        s > threshold
                    ),

                    light="unknown",

                    scene="unknown",

                    positive_mask_pixels_at_256=int(
                        m.sum()
                    )
                )
            )

        # 生成像素级异常热力图
        # 所有实验组采用相同的双线性插值

        grid = torch.from_numpy(
            maps
        ).to(device).unsqueeze(1)

        heat = torch.nn.functional.interpolate(
            grid,
            size=(b.SIZE, b.SIZE),
            mode="bilinear",
            align_corners=False
        ).squeeze(1).cpu().numpy()

        summary = dict(

            threshold=threshold,

            bank_size=512 if key == "A3" else 1024,

            image=b.image_metrics(rows),

            pixels_256=b.pixel_metrics(
                masks,
                heat
            ),

            bad_masks_lost_on_resize=sum(
                r["label"]
                and not r["positive_mask_pixels_at_256"]
                for r in rows
            )
        )

        # 保存每张图片的异常分数

        b.save_json(
            folder / "scores.json",
            rows
        )

        # 保存校准数据

        b.save_json(
            folder / "calibration.json",
            [
                dict(
                    path=p.relative_to(cat).as_posix(),
                    score=float(s)
                )
                for p, s in zip(val, cs)
            ]
        )

        # 保存典型案例和失败案例

        b.save_json(
            folder / "cases.json",
            b.export_cases(
                folder,
                cat,
                rows,
                heat,
                masks
            )
        )

        # 保存局部异常分数

        np.savez_compressed(
            folder / "patch_scores.npz",
            scores=maps,
            sample_id=np.array([
                p.relative_to(cat).as_posix()
                for p in test
            ])
        )

        summaries[key] = summary

    # ======================================
    # 保存最终实验指标
    # ======================================

    b.save_json(
        args.out / "metrics.json",
        summaries
    )

    # 保存实验配置

    b.save_json(
        args.out / "config.json",
        dict(
            category=args.category,
            gamma=args.gamma,
            seed=42,
            device=str(device),
            batch=args.batch,
            torch=torch.__version__,
            anomalib=b.anomalib.__version__,

            candidate_counts=[
                len(p),
                len(p0),
                len(pa)
            ] if isinstance(p, torch.Tensor)
            else [8192, 4096, 4096],

            fit_baseline_seconds=base_time,

            fit_dual_seconds=dual_time,

            combined_evaluation_seconds=(
                time.perf_counter() - t
            ),

            peak_cuda_bytes=(
                torch.cuda.max_memory_allocated(device)
                if device.type == "cuda"
                else None
            ),

            pixel_map=(
                "bilinear only; "
                "not historical smoothed maps"
            ),

            split="test_public exploratory only",

            light_metadata="unverified; unknown"
        )
    )

    print("\n" + "=" * 50)
    print("EXPERIMENT COMPLETED")
    print("=" * 50)

    print(
        json.dumps(
            summaries,
            indent=2
        )
    )

    print("\nResults saved to:", args.out)


# ==========================================
# 7. 程序入口
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        type=Path,
        default=None
    )

    parser.add_argument(
        "--category",
        default="can"
    )

    parser.add_argument(
        "--gamma",
        type=float,
        default=0.8
    )

    parser.add_argument(
        "--out",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--device",
        default="cpu"
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=8
    )

    args = parser.parse_args()

    if args.root is None:

        args.root = Path(
            Path("data_root.txt").read_text(
                encoding="utf-8"
            ).strip()
        )

    run(args)
