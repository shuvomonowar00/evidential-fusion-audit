"""Phase 0 (P0.2): Extract once-frozen ResNet, Wav2Vec2, and BERT embeddings for DS9 (LUMA).

Strictly separates the 25,200 ID samples (42 classes) from the 3,859 OOD samples (8 classes)
and writes standardized .npz archives + SHA-256 manifest to LUMA_DIR.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def _bootstrap_sys_path() -> Path:
    here = Path(__file__).resolve()
    exp_root = here.parents[2]
    if str(exp_root) not in sys.path:
        sys.path.insert(0, str(exp_root))
    return exp_root


_bootstrap_sys_path()

from src.data.loaders import compute_sha256  # noqa: E402
from src.utils.env import resolve_environment  # noqa: E402


def _extract_image_embeddings(
    images: list[Any],
    model_name: str,
    batch_size: int,
    device: str,
) -> np.ndarray:
    """Extract frozen ResNet/CNN image embeddings with eval() + no_grad()."""
    import torch
    import torchvision.models as tv_models
    import torchvision.transforms as T
    from PIL import Image

    if model_name == "resnet18":
        weights = tv_models.ResNet18_Weights.DEFAULT
        backbone = tv_models.resnet18(weights=weights)
    elif model_name == "resnet50":
        weights = tv_models.ResNet50_Weights.DEFAULT
        backbone = tv_models.resnet50(weights=weights)
    else:
        raise ValueError(f"Unsupported --image-model {model_name!r}; expected 'resnet18' or 'resnet50'.")

    backbone.fc = torch.nn.Identity()
    backbone.eval()
    backbone.to(device)
    for p in backbone.parameters():
        p.requires_grad_(False)

    transform = T.Compose(
        [
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    feats: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch_imgs = images[start : start + batch_size]
            tensors = []
            for img in batch_imgs:
                if hasattr(img, "detach"):
                    img = img.detach().cpu().numpy()
                if isinstance(img, np.ndarray):
                    arr = img
                    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[2] not in (1, 3):
                        arr = np.transpose(arr, (1, 2, 0))
                    if arr.dtype != np.uint8:
                        arr = np.clip(arr if arr.max() > 1.0 else arr * 255.0, 0, 255).astype(np.uint8)
                    pil_img = Image.fromarray(arr).convert("RGB")
                elif isinstance(img, (str, Path)):
                    pil_img = Image.open(img).convert("RGB")
                else:
                    pil_img = img.convert("RGB")
                tensors.append(transform(pil_img))
            x = torch.stack(tensors, dim=0).to(device)
            emb = backbone(x).cpu().numpy().astype(np.float32)
            feats.append(emb)
    return np.concatenate(feats, axis=0)


def _extract_audio_embeddings(
    audio_items: list[Any],
    model_name: str,
    batch_size: int,
    device: str,
    target_sr: int = 16000,
) -> np.ndarray:
    """Extract frozen Wav2Vec2 mean-pooled audio embeddings with eval() + no_grad()."""
    import torch
    import torchaudio
    from transformers import AutoFeatureExtractor, Wav2Vec2Model

    extractor = AutoFeatureExtractor.from_pretrained(model_name)
    model = Wav2Vec2Model.from_pretrained(model_name)
    model.eval()
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)

    feats: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(audio_items), batch_size):
            batch = audio_items[start : start + batch_size]
            waveforms: list[np.ndarray] = []
            for item in batch:
                if isinstance(item, dict) and "array" in item:
                    wav = np.asarray(item["array"], dtype=np.float32)
                    sr = int(item.get("sampling_rate", target_sr))
                elif isinstance(item, (str, Path)):
                    wav_t, sr = torchaudio.load(str(item))
                    wav = wav_t.mean(dim=0).numpy().astype(np.float32)
                else:
                    wav = np.asarray(item, dtype=np.float32).reshape(-1)
                    sr = target_sr

                if wav.ndim > 1:
                    wav = wav.mean(axis=0)
                if sr != target_sr:
                    wav = torchaudio.functional.resample(torch.from_numpy(wav), sr, target_sr).numpy()
                waveforms.append(wav)

            inputs = extractor(waveforms, sampling_rate=target_sr, return_tensors="pt", padding=True)
            input_values = inputs["input_values"].to(device)
            attn_mask = inputs.get("attention_mask")
            if attn_mask is not None:
                attn_mask = attn_mask.to(device)

            out = model(input_values=input_values, attention_mask=attn_mask).last_hidden_state
            emb = out.mean(dim=1).cpu().numpy().astype(np.float32)
            feats.append(emb)
    return np.concatenate(feats, axis=0)


def _extract_text_embeddings(
    texts: list[str],
    model_name: str,
    batch_size: int,
    device: str,
    max_length: int = 128,
) -> np.ndarray:
    """Extract frozen BERT mean-pooled text embeddings with eval() + no_grad()."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)

    feats: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_txt = [str(t) for t in texts[start : start + batch_size]]
            enc = tokenizer(
                batch_txt,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            out = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = ((out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)).cpu().numpy().astype(np.float32)
            feats.append(emb)
    return np.concatenate(feats, axis=0)


def _load_compiled_luma_records(luma_compiled_dir: Path) -> tuple[dict[str, list[Any]], dict[str, list[Any]]]:
    """Load compiled bezirganyan/LUMA files produced by compile_dataset.py -c cfg/default.yml."""
    import pandas as pd

    data_root = luma_compiled_dir / "data" if (luma_compiled_dir / "data").exists() else luma_compiled_dir
    audio_root = data_root / "audio"

    def _read_split(split_tag: str) -> dict[str, list[Any]]:
        img_df = pd.read_pickle(data_root / f"image_data_{split_tag}.pickle")
        aud_df = pd.read_csv(audio_root / f"datalist_{split_tag}.csv")
        txt_df = pd.read_csv(data_root / f"text_data_{split_tag}.tsv", sep="\t")
        if not (len(img_df) == len(aud_df) == len(txt_df)):
            raise ValueError(
                f"LUMA {split_tag} modality length mismatch: "
                f"image={len(img_df)}, audio={len(aud_df)}, text={len(txt_df)}"
            )
        return {
            "image": img_df["image"].tolist(),
            "audio": [str(audio_root / p) for p in aud_df["path"].tolist()],
            "text": txt_df["text"].tolist(),
            "label": img_df["label"].tolist(),
        }

    tr_rec = _read_split("train")
    te_rec = _read_split("test")
    id_records = {k: tr_rec[k] + te_rec[k] for k in ("image", "audio", "text", "label")}
    ood_records = _read_split("ood")
    return id_records, ood_records


def _load_luma_records(
    hf_repo: str,
    luma_raw_dir: Path | None,
    luma_compiled_dir: Path | None,
) -> tuple[dict[str, list[Any]], dict[str, list[Any]]]:
    """Load LUMA ID and OOD raw records from compiled bezirganyan/LUMA or HuggingFace."""
    if luma_compiled_dir is not None:
        return _load_compiled_luma_records(luma_compiled_dir)

    from datasets import load_dataset, load_from_disk

    if luma_raw_dir is not None and luma_raw_dir.exists():
        ds_dict = load_from_disk(str(luma_raw_dir))
    else:
        ds_dict = load_dataset(hf_repo)

    # Support either explicit ("train"/"test"/"ood") or ("id"/"ood") split naming in bezirganyan/LUMA
    id_records: dict[str, list[Any]] = {"image": [], "audio": [], "text": [], "label": []}
    ood_records: dict[str, list[Any]] = {"image": [], "audio": [], "text": [], "label": []}

    def _detect_col(cols: list[str], candidates: tuple[str, ...]) -> str:
        lower = {c.lower(): c for c in cols}
        for cand in candidates:
            if cand in lower:
                return lower[cand]
        raise KeyError(f"Could not find any of {candidates} in LUMA columns {cols}")

    for split_name, split_ds in ds_dict.items():
        cols = list(split_ds.column_names)
        img_col = _detect_col(cols, ("image", "img"))
        aud_col = _detect_col(cols, ("audio", "sound", "wav"))
        txt_col = _detect_col(cols, ("text", "passage", "caption"))
        lbl_col = _detect_col(cols, ("label", "class", "target", "y"))
        ood_flag_col = next((c for c in cols if c.lower() in {"is_ood", "ood"}), None)

        is_ood_split = "ood" in split_name.lower()
        for row in split_ds:
            target = ood_records if (is_ood_split or (ood_flag_col and bool(row[ood_flag_col]))) else id_records
            target["image"].append(row[img_col])
            target["audio"].append(row[aud_col])
            target["text"].append(row[txt_col])
            target["label"].append(row[lbl_col])

    return id_records, ood_records


def _save_frozen_npz(
    out_path: Path,
    img_emb: np.ndarray,
    aud_emb: np.ndarray,
    txt_emb: np.ndarray,
    raw_labels: list[Any],
) -> dict[str, Any]:
    """Normalize labels to contiguous 0..K-1, assert finiteness, and save compressed .npz."""
    unique_labels, y = np.unique(np.asarray(raw_labels), return_inverse=True)
    y = y.astype(np.int64)
    for name, arr in [("image", img_emb), ("audio", aud_emb), ("text", txt_emb)]:
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values detected in extracted {name} embeddings for {out_path.name}")
        if arr.shape[0] != y.shape[0]:
            raise ValueError(f"Row mismatch in {name}: {arr.shape[0]} != {y.shape[0]}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_path),
        view_0=img_emb,
        view_1=aud_emb,
        view_2=txt_emb,
        y=y,
        raw_label_names=np.asarray([str(v) for v in unique_labels]),
    )
    return {
        "path": str(out_path),
        "sha256": compute_sha256(out_path),
        "n_samples": int(y.shape[0]),
        "n_classes": int(unique_labels.size),
        "view_dims": [int(img_emb.shape[1]), int(aud_emb.shape[1]), int(txt_emb.shape[1])],
        "raw_labels": [str(v) for v in unique_labels],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract frozen ResNet/Wav2Vec2/BERT embeddings for DS9 (LUMA).")
    parser.add_argument("--mode", default="auto", choices=["auto", "kaggle", "colab", "local"])
    parser.add_argument("--hf-repo", default="bezirganyan/LUMA", help="HuggingFace dataset ID.")
    parser.add_argument("--luma-compiled-dir", default=None, help="Path to bezirganyan/LUMA repo/data after compile_dataset.py.")
    parser.add_argument("--luma-raw-dir", default=None, help="Optional local HF load_from_disk directory.")
    parser.add_argument("--out-dir", default=None, help="Output directory for luma_id_frozen.npz & luma_ood_frozen.npz.")
    parser.add_argument("--image-model", default="resnet18", choices=["resnet18", "resnet50"])
    parser.add_argument("--audio-model", default="facebook/wav2vec2-base")
    parser.add_argument("--text-model", default="bert-base-uncased")
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ctx = resolve_environment(mode=args.mode, seed=42)
    out_dir = Path(args.out_dir).resolve() if args.out_dir else ctx.luma_dir
    luma_raw_dir = Path(args.luma_raw_dir).resolve() if args.luma_raw_dir else None
    luma_compiled_dir = Path(args.luma_compiled_dir).resolve() if args.luma_compiled_dir else None
    ds9_cfg = ctx.configs["datasets"]["external_validity"]["DS9"]

    print(f"=== Phase 0 (P0.2) Frozen LUMA Extraction ===")
    print(f"Mode: {ctx.mode} | Device: {ctx.device} | Out Dir: {out_dir}")

    id_rec, ood_rec = _load_luma_records(args.hf_repo, luma_raw_dir, luma_compiled_dir)
    n_id, n_ood = len(id_rec["label"]), len(ood_rec["label"])
    id_set, ood_set = set(id_rec["label"]), set(ood_rec["label"])
    if id_set & ood_set:
        raise ValueError(f"ID and OOD class sets overlap: {sorted(id_set & ood_set)}")

    if n_id != ds9_cfg["id_samples"] or len(id_set) != ds9_cfg["id_classes"]:
        raise ValueError(
            f"LUMA ID count/classes mismatch: got ({n_id}, {len(id_set)}), "
            f"expected ({ds9_cfg['id_samples']}, {ds9_cfg['id_classes']})"
        )
    if n_ood != ds9_cfg["ood_samples"] or len(ood_set) != ds9_cfg["ood_classes"]:
        raise ValueError(
            f"LUMA OOD count/classes mismatch: got ({n_ood}, {len(ood_set)}), "
            f"expected ({ds9_cfg['ood_samples']}, {ds9_cfg['ood_classes']})"
        )

    print(f"Verified LUMA raw splits: ID={n_id} ({len(id_set)} classes), OOD={n_ood} ({len(ood_set)} classes)")

    id_img = _extract_image_embeddings(id_rec["image"], args.image_model, args.batch_size, ctx.device)
    id_aud = _extract_audio_embeddings(id_rec["audio"], args.audio_model, args.batch_size, ctx.device)
    id_txt = _extract_text_embeddings(id_rec["text"], args.text_model, args.batch_size, ctx.device)

    ood_img = _extract_image_embeddings(ood_rec["image"], args.image_model, args.batch_size, ctx.device)
    ood_aud = _extract_audio_embeddings(ood_rec["audio"], args.audio_model, args.batch_size, ctx.device)
    ood_txt = _extract_text_embeddings(ood_rec["text"], args.text_model, args.batch_size, ctx.device)

    id_meta = _save_frozen_npz(out_dir / "luma_id_frozen.npz", id_img, id_aud, id_txt, id_rec["label"])
    ood_meta = _save_frozen_npz(out_dir / "luma_ood_frozen.npz", ood_img, ood_aud, ood_txt, ood_rec["label"])

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": ctx.git_commit,
        "source_repo": args.hf_repo,
        "license": ds9_cfg["license"],
        "frozen_encoders": {
            "image": args.image_model,
            "audio": args.audio_model,
            "text": args.text_model,
        },
        "id_archive": id_meta,
        "ood_archive": ood_meta,
    }
    manifest_path = out_dir / "luma_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    print("Saved frozen ID archive :", id_meta["path"], "| dims:", id_meta["view_dims"])
    print("Saved frozen OOD archive:", ood_meta["path"], "| dims:", ood_meta["view_dims"])
    print("Saved LUMA manifest     :", manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
