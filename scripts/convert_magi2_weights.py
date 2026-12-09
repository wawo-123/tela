#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DTYPE_SIZES: dict[str, int] = {
    "F64": 8,
    "I64": 8,
    "F32": 4,
    "I32": 4,
    "F16": 2,
    "BF16": 2,
    "I8": 1,
    "U8": 1,
    "F8_E4M3": 1,
}

LAYER_RE = re.compile(r"(?:^|\.)(?:layers|blocks|transformer_blocks)\.(\d+)\.")
QWEN35_SKIP_PREFIXES = ("model.visual.", "visual.", "lm_head.", "mtp.")
QWEN35_SKIP_EXACT = {"lm_head.weight"}
QWEN35_KEEP_BF16_SUFFIXES = (
    ".in_proj_a.weight",
    ".in_proj_b.weight",
    ".embed_tokens.weight",
)
MAGI2_KEEP_BF16_SUBSTRINGS = (
    "norm",
    "bias",
    "embed",
    "patch",
    "proj_out",
    "final",
    "router",
    "gate_router",
    "mhc",
    "phi_",
    "alpha_",
    "sink",
    "conv1d",
    "A_log",
    "dt_bias",
)


@dataclass(frozen=True)
class SourceTensor:
    name: str
    shard: Path
    dtype: str
    shape: list[int]


@dataclass(frozen=True)
class OutputSpec:
    name: str
    dtype: str
    shape: list[int]
    nbytes: int


def _round_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def _tensor_bytes(t: Any) -> bytes:
    if sys.byteorder != "little":
        raise RuntimeError("convert_magi2_weights.py requires a little-endian host")
    c = t.detach().cpu().contiguous()
    nbytes = c.numel() * c.element_size()
    if nbytes == 0:
        return b""
    return ctypes.string_at(c.data_ptr(), nbytes)


def _read_st_header(st_path: Path) -> tuple[dict[str, Any], int]:
    with open(st_path, "rb") as fp:
        raw_len = fp.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"{st_path}: truncated safetensors header")
        (hdr_len,) = struct.unpack("<Q", raw_len)
        header = json.loads(fp.read(hdr_len).decode("utf-8"))
    return header, 8 + hdr_len


def _discover_safetensors(src: Path) -> list[SourceTensor]:
    if src.is_dir():
        idx = src / "model.safetensors.index.json"
        if idx.is_file():
            src = idx
        elif (src / "model.safetensors").is_file():
            src = src / "model.safetensors"
        else:
            candidates = sorted(src.glob("*.safetensors"))
            if len(candidates) == 1:
                src = candidates[0]
            else:
                raise FileNotFoundError(f"{src}: no model.safetensors or index json found")

    shards: list[Path] = []
    allowed_by_shard: dict[Path, set[str]] | None = None
    if src.name.endswith(".index.json"):
        data = json.loads(src.read_text(encoding="utf-8"))
        wm: dict[str, str] = data["weight_map"]
        allowed_by_shard = {}
        for k, rel in wm.items():
            sp = src.parent / rel
            allowed_by_shard.setdefault(sp, set()).add(k)
        shards = sorted(allowed_by_shard.keys())
    else:
        shards = [src]

    out: list[SourceTensor] = []
    for sp in shards:
        hdr, _ = _read_st_header(sp)
        allowed = allowed_by_shard[sp] if allowed_by_shard is not None else None
        for name, entry in hdr.items():
            if name == "__metadata__":
                continue
            if allowed is not None and name not in allowed:
                continue
            out.append(SourceTensor(name=name, shard=sp, dtype=entry["dtype"], shape=[int(d) for d in entry["shape"]]))
    return out


def _layer_sort_key(name: str) -> tuple[int, int, str]:
    m = LAYER_RE.search(name)
    if m:
        return (1, int(m.group(1)), name)
    if "embed" in name or "patch" in name or "pos_embed" in name:
        return (0, 0, name)
    return (2, 0, name)


def _keep_tensor(component: str, name: str, max_layers: int | None) -> bool:
    if component == "text_encoder":
        if name in QWEN35_SKIP_EXACT or name.startswith(QWEN35_SKIP_PREFIXES):
            return False
        m = LAYER_RE.search(name)
        if m and max_layers is not None and int(m.group(1)) >= max_layers:
            return False
        return True
    if component == "audio_vae":
        return name.startswith("pretransform.model.decoder.")
    return True


def _is_preview_moe_3d(component: str, st: SourceTensor) -> bool:
    return (
        component == "preview"
        and len(st.shape) == 3
        and st.name.endswith(("mlp.moe_mlp.W_gate", "mlp.moe_mlp.W_up", "mlp.moe_mlp.W_down"))
    )


def _should_quantize(component: str, quant: str, st: SourceTensor) -> bool:
    if quant == "bf16":
        return False
    is_moe_3d = _is_preview_moe_3d(component, st)
    if not st.name.endswith(".weight") and not is_moe_3d:
        return False
    if st.dtype not in ("BF16", "F16", "F32"):
        return False
    if len(st.shape) not in (2, 3):
        return False
    if component == "text_encoder":
        if any(st.name.endswith(sfx) for sfx in QWEN35_KEEP_BF16_SUFFIXES):
            return False
        if len(st.shape) != 2:
            return False
        if quant == "int8":
            return st.shape[1] >= 256 and (st.shape[1] % 256 == 0)
        return st.shape[1] >= 128
    low = st.name.lower()
    if any(tok in low for tok in MAGI2_KEEP_BF16_SUBSTRINGS):
        return False
    eff_cols = st.shape[1] if is_moe_3d else st.shape[-1]
    if quant == "int8":
        return eff_cols >= 256 and (eff_cols % 256 == 0)
    return eff_cols >= 128


def _plan_output_specs(
    sources: list[SourceTensor],
    component: str,
    quant: str,
    group_size: int,
) -> list[tuple[SourceTensor, bool, bool, list[OutputSpec]]]:
    plan: list[tuple[SourceTensor, bool, bool, list[OutputSpec]]] = []
    for st in sources:
        transpose_moe = _is_preview_moe_3d(component, st)
        eff_shape = [st.shape[0], st.shape[2], st.shape[1]] if transpose_moe else list(st.shape)
        do_q = _should_quantize(component, quant, st)
        if not do_q:
            n_elems = 1
            for d in eff_shape:
                n_elems *= d
            plan.append((st, False, transpose_moe, [OutputSpec(st.name, st.dtype, eff_shape, n_elems * DTYPE_SIZES[st.dtype])]))
            continue

        stem = st.name[: -len(".weight")] if st.name.endswith(".weight") else st.name
        cols = eff_shape[-1]
        if quant == "int8" and (cols % 256 != 0):
            n_elems = 1
            for d in eff_shape:
                n_elems *= d
            plan.append((st, False, transpose_moe, [OutputSpec(st.name, st.dtype, eff_shape, n_elems * DTYPE_SIZES[st.dtype])]))
            continue
        if quant == "int8":
            n_elems = 1
            for d in eff_shape:
                n_elems *= d
            sc_shape = eff_shape[:-1] + [1]
            sc_elems = 1
            for d in sc_shape:
                sc_elems *= d
            plan.append(
                (
                    st,
                    True,
                    transpose_moe,
                    [
                        OutputSpec(st.name, "I8", eff_shape, n_elems),
                        OutputSpec(f"{stem}.weight_scale", "F32", sc_shape, sc_elems * 4),
                    ],
                )
            )
        elif quant == "int8_groupwise":
            if cols % group_size != 0:
                n_elems = 1
                for d in eff_shape:
                    n_elems *= d
                plan.append((st, False, transpose_moe, [OutputSpec(st.name, st.dtype, eff_shape, n_elems * DTYPE_SIZES[st.dtype])]))
                continue
            n_elems = 1
            for d in eff_shape:
                n_elems *= d
            sc_shape = eff_shape[:-1] + [cols // group_size]
            sc_elems = 1
            for d in sc_shape:
                sc_elems *= d
            plan.append(
                (
                    st,
                    True,
                    transpose_moe,
                    [
                        OutputSpec(st.name, "I8", eff_shape, n_elems),
                        OutputSpec(f"{stem}.weight_scale", "F32", sc_shape, sc_elems * 4),
                    ],
                )
            )
        elif quant == "w4a8_signmag":
            padded_cols = _round_up(cols, 128)
            lead = eff_shape[:-1]
            lead_prod = 1
            for d in lead:
                lead_prod *= d
            inv_shape = (lead[:-1] + [padded_cols]) if len(eff_shape) == 3 else [padded_cols]
            inv_elems = 1
            for d in inv_shape:
                inv_elems *= d
            plan.append(
                (
                    st,
                    True,
                    transpose_moe,
                    [
                        OutputSpec(f"{stem}.packed", "U8", lead + [padded_cols // 2], lead_prod * (padded_cols // 2)),
                        OutputSpec(
                            f"{stem}.group_scale", "U8", lead + [padded_cols // 16], lead_prod * (padded_cols // 16)
                        ),
                        OutputSpec(f"{stem}.channel_scale", "F32", lead, lead_prod * 4),
                        OutputSpec(f"{stem}.inv_smooth", "F32", inv_shape, inv_elems * 4),
                    ],
                )
            )
        else:
            raise ValueError(f"unsupported quant format: {quant}")
    return plan


def _convrot256(wf: Any, torch: Any) -> Any:
    cols = wf.shape[-1]
    if cols % 256 != 0:
        raise ValueError(f"convrot256 requires cols % 256 == 0, got {cols}")
    q4 = torch.tensor(
        [
            [0.5, 0.5, 0.5, -0.5],
            [0.5, 0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5, 0.5],
        ],
        dtype=torch.float32,
        device=wf.device,
    )
    q16 = torch.kron(q4, q4)
    lead = list(wf.shape[:-1])
    x16 = wf.reshape(*lead, cols // 256, 16, 16)
    return torch.matmul(torch.matmul(q16, x16), q16).reshape(*lead, cols)


def _quantize_int8_per_row(w: Any, torch: Any) -> list[Any]:
    wf = _convrot256(w.float(), torch)
    scale = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30) / 127.0
    q = (wf / scale).round().clamp(-127, 127).to(torch.int8)
    return [q, scale.to(torch.float32)]


def _quantize_int8_groupwise(w: Any, group_size: int, torch: Any) -> list[Any]:
    wf = w.float()
    lead = list(wf.shape[:-1])
    cols = wf.shape[-1]
    groups = cols // group_size
    wg = wf.reshape(*lead, groups, group_size)
    scale = wg.abs().amax(dim=-1).clamp(min=1e-6) / 127.0
    q = (wg / scale.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8).reshape(*lead, cols)
    return [q, scale.to(torch.float32)]


def _quantize_w4a8_signmag(w: Any, torch: Any) -> list[Any]:
    wf = w.float()
    lead = list(wf.shape[:-1])
    cols = wf.shape[-1]
    padded_cols = _round_up(cols, 128)
    if padded_cols > cols:
        pad = torch.zeros(*lead, padded_cols - cols, dtype=torch.float32, device=wf.device)
        wf = torch.cat([wf, pad], dim=-1)

    row_amax = wf.abs().amax(dim=-1).clamp(min=1e-8)
    channel_scale = row_amax / 126.0
    w_norm = wf / channel_scale.unsqueeze(-1)

    w_grp = w_norm.reshape(*lead, padded_cols // 16, 16)
    grp_amax = w_grp.abs().amax(dim=-1)
    group_scale = torch.ceil(grp_amax / 7.0).clamp(1.0, 18.0)

    mag = (w_grp.abs() / group_scale.unsqueeze(-1)).round().clamp(0.0, 7.0).to(torch.uint8)
    sign = ((w_grp < 0) & (mag > 0)).to(torch.uint8) << 3
    nib = (sign | mag).reshape(*lead, padded_cols // 128, 2, 64)
    packed = (nib[..., 0, :] | (nib[..., 1, :] << 4)).reshape(*lead, padded_cols // 2).contiguous()

    inv_shape = (lead[:-1] + [padded_cols]) if len(lead) == 2 else [padded_cols]
    inv_smooth = torch.ones(inv_shape, dtype=torch.float32, device=wf.device)
    return [packed, group_scale.to(torch.uint8), channel_scale.to(torch.float32), inv_smooth]


def _stream_write_safetensors(
    plan: list[tuple[SourceTensor, bool, bool, list[OutputSpec]]],
    dst_path: Path,
    quant: str,
    group_size: int,
    device_str: str,
    metadata: dict[str, str],
) -> None:
    import torch
    from safetensors import safe_open

    header: dict[str, Any] = {"__metadata__": dict(metadata)}
    offset = 0
    for _, _, _, specs in plan:
        for sp in specs:
            end = offset + sp.nbytes
            header[sp.name] = {"dtype": sp.dtype, "shape": sp.shape, "data_offsets": [offset, end]}
            offset = end

    hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f"{dst_path.name}.tmp.{os.getpid()}")
    open_handles: dict[Path, Any] = {}
    dev = torch.device(device_str)

    try:
        with open(tmp_path, "wb") as fp:
            fp.write(struct.pack("<Q", len(hdr_bytes)))
            fp.write(hdr_bytes)
            for idx, (src_t, do_q, transpose_moe, specs) in enumerate(plan):
                handle = open_handles.get(src_t.shard)
                if handle is None:
                    if len(open_handles) >= 4:
                        open_handles.clear()
                    handle = safe_open(str(src_t.shard), framework="pt", device="cpu")
                    open_handles[src_t.shard] = handle
                tensor = handle.get_tensor(src_t.name)
                if transpose_moe:
                    tensor = tensor.transpose(1, 2).contiguous()
                if not do_q:
                    raw = _tensor_bytes(tensor)
                    if len(raw) != specs[0].nbytes:
                        raise ValueError(f"{src_t.name}: byte size mismatch {len(raw)} != {specs[0].nbytes}")
                    fp.write(raw)
                else:
                    wt = tensor.to(dev, non_blocking=False)
                    if quant == "int8":
                        outs = _quantize_int8_per_row(wt, torch)
                    elif quant == "int8_groupwise":
                        outs = _quantize_int8_groupwise(wt, group_size, torch)
                    elif quant == "w4a8_signmag":
                        outs = _quantize_w4a8_signmag(wt, torch)
                    else:
                        raise ValueError(f"unsupported quant: {quant}")
                    for sp, out_t in zip(specs, outs):
                        raw = _tensor_bytes(out_t)
                        if len(raw) != sp.nbytes:
                            raise ValueError(f"{sp.name}: byte size mismatch {len(raw)} != {sp.nbytes}")
                        fp.write(raw)
                    del wt, outs
                del tensor
                if (idx + 1) % 100 == 0 or idx + 1 == len(plan):
                    print(f"  [{idx + 1}/{len(plan)}] written ({dst_path.name})", flush=True)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_path, dst_path)
    except BaseException:
        open_handles.clear()
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    finally:
        open_handles.clear()


def _convert_audio_vae_ckpt(src: Path, dst: Path) -> None:
    import torch

    if src.is_dir():
        for cand in ("model.ckpt", "model.safetensors"):
            if (src / cand).is_file():
                src = src / cand
                break

    if src.suffix == ".safetensors":
        sources = [s for s in _discover_safetensors(src) if _keep_tensor("audio_vae", s.name, None)]
        sources.sort(key=lambda s: s.name)
        plan = _plan_output_specs(sources, "audio_vae", "bf16", 64)
        _stream_write_safetensors(plan, dst, "bf16", 64, "cpu", {"format": "pt", "component": "magi2_audio_vae"})
        return

    raw = torch.load(str(src), map_location="cpu", weights_only=True)
    if isinstance(raw, dict) and isinstance(raw.get("state_dict"), dict):
        raw = raw["state_dict"]
    if not isinstance(raw, dict):
        raise ValueError(f"{src}: expected dict checkpoint")

    from safetensors.torch import save_file

    kept: dict[str, Any] = {}
    for k in sorted(raw.keys()):
        if not k.startswith("pretransform.model.decoder."):
            continue
        v = raw[k]
        if isinstance(v, torch.Tensor):
            kept[k] = v.detach().cpu().contiguous()
    if not kept:
        raise ValueError(f"{src}: no pretransform.model.decoder.* tensors found")

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    try:
        save_file(kept, str(tmp), metadata={"format": "pt", "component": "magi2_audio_vae"})
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _convert_wan22_vae(src: Path, dst: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    tool = repo_root / "tools" / "convert_wan22_vae.py"
    if not tool.is_file():
        raise FileNotFoundError(f"missing Wan2.2 converter: {tool}")
    if src.is_dir():
        src = src / "Wan2.2_VAE.pth"
    subprocess.run([sys.executable, str(tool), str(src), str(dst)], check=True)


def _copy_sidecars(src: Path, dst_dir: Path) -> None:
    src_dir = src if src.is_dir() else src.parent
    for fname in ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        cand = src_dir / fname
        if cand.is_file():
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cand, dst_dir / fname)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prepare and optionally quantize MAGI-2 Preview weights for tela")
    ap.add_argument(
        "--component",
        required=True,
        choices=("text_encoder", "preview", "refiner", "video_vae", "audio_vae"),
        help="MAGI-2 component to convert",
    )
    ap.add_argument("input", type=Path, help="Input checkpoint file or directory")
    ap.add_argument("output", type=Path, help="Output .safetensors path (or directory for text_encoder)")
    ap.add_argument(
        "--quant",
        default="bf16",
        choices=("bf16", "int8", "int8_groupwise", "w4a8_signmag"),
        help="Target linear weight format (default: bf16)",
    )
    ap.add_argument("--group-size", type=int, default=64, choices=(64, 128), help="Group size for int8_groupwise")
    ap.add_argument(
        "--max-layers",
        type=int,
        default=None,
        help="Keep layers < max-layers (default: 62 for text_encoder, all otherwise)",
    )
    ap.add_argument("--device", default="cpu", help="PyTorch device for quantization (e.g. cpu, cuda)")
    args = ap.parse_args(argv)

    if args.component == "video_vae":
        _convert_wan22_vae(args.input, args.output)
        return 0

    if args.component == "audio_vae":
        _convert_audio_vae_ckpt(args.input, args.output)
        print(f"converted audio_vae -> {args.output}")
        return 0

    max_layers = args.max_layers
    if args.component == "text_encoder" and max_layers is None:
        max_layers = 62

    dst_file = args.output
    if dst_file.suffix != ".safetensors":
        dst_file.mkdir(parents=True, exist_ok=True)
        _copy_sidecars(args.input, dst_file)
        dst_file = dst_file / "model.safetensors"

    sources = _discover_safetensors(args.input)
    kept = [s for s in sources if _keep_tensor(args.component, s.name, max_layers)]
    kept.sort(key=lambda s: _layer_sort_key(s.name))
    if not kept:
        raise ValueError(f"{args.input}: no tensors matched component={args.component}")

    plan = _plan_output_specs(kept, args.component, args.quant, args.group_size)
    total_out = sum(sp.nbytes for _, _, _, specs in plan for sp in specs)
    print(
        f"converting {args.component}: {len(kept)}/{len(sources)} tensors -> {dst_file} "
        f"(quant={args.quant}, est={total_out / 1e9:.2f} GB, device={args.device})",
        flush=True,
    )
    _stream_write_safetensors(
        plan,
        dst_file,
        args.quant,
        args.group_size,
        args.device,
        metadata={"format": "pt", "component": args.component, "quant": args.quant},
    )
    print(f"done: {dst_file} ({dst_file.stat().st_size / 1e9:.2f} GB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
