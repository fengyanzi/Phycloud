"""PhyCloud Studio: local interactive & industrial batch server for PhyCloud v9.0.

Launch:
    python -m street3d.studio --port 8765

Features:
- Hardware auto-detection (CUDA GPU / VRAM / CPU cores / RAM) & 4 performance tiers;
- Fast low-res preview + multi-seed retry history with instant binary WebGL2 hot-reload;
- Base-map upload (drag & drop or built-in samples);
- Offline high-performance float32 rendering (street3d.still with ground-image & 3-order scattering);
- Industrial batch dataset production (cloudsim_v5 2D nadir + labels or street3d 3D volumes).
"""
from __future__ import annotations

import argparse
import base64
from collections import OrderedDict
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import threading
import time
import uuid

import numpy as np
from PIL import Image
import sys
import types
import torch

# Python <3.11 environments (e.g. shared venvs) may have anyio without exceptiongroup.
try:
    import exceptiongroup as _eg  # noqa: F401
except ImportError:
    if sys.version_info < (3, 11):
        _eg_mod = types.ModuleType("exceptiongroup")

        class _BaseExceptionGroup(BaseException):
            def __init__(self, message, exceptions):
                super().__init__(message)
                self.message = message
                self.exceptions = tuple(exceptions)

            def subgroup(self, condition):
                matched = [
                    e for e in self.exceptions
                    if (isinstance(e, condition) if isinstance(condition, type) else condition(e))
                ]
                return type(self)(self.message, matched) if matched else None

            def split(self, condition):
                yes, no = [], []
                for e in self.exceptions:
                    (yes if (isinstance(e, condition) if isinstance(condition, type) else condition(e)) else no).append(e)
                return (
                    type(self)(self.message, yes) if yes else None,
                    type(self)(self.message, no) if no else None,
                )

        class _ExceptionGroup(_BaseExceptionGroup, Exception):
            pass

        _eg_mod.BaseExceptionGroup = _BaseExceptionGroup
        _eg_mod.ExceptionGroup = _ExceptionGroup
        sys.modules["exceptiongroup"] = _eg_mod

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field
import uvicorn

from cloudsim_v5 import CLOUD_TYPES, MIXED_RECIPES, Scene
from cloudsim_v5.__main__ import render_case
from cloudsim_v5.config import (
    CONVECTIVE_KINDS,
    GROUND_KINDS,
    ICE_KINDS,
    STRATOCUMULUS_KINDS,
    TYPE_LABELS,
    WAVE_KINDS,
    parse_custom_recipe,
)
from .build import (
    ROOT,
    _encode_ground,
    describe,
    encode_volume_buffers,
    generate,
    pack,
)
from .labels import targets as compute_direct_labels
from .still import display_srgb, preset_view, render as render_still

REPO_ROOT = ROOT.parent
SESSION_DIR = REPO_ROOT / "output" / "studio_session"
UPLOAD_DIR = SESSION_DIR / "uploads"
EXPORT_DIR = SESSION_DIR / "exports"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="PhyCloud Studio v9.0")

# Thread-safe LRU cache of generated volumes (keeps float32 arrays for instant export / filmstrip switch)
_VOL_LOCK = threading.Lock()
_VOL_CACHE: OrderedDict[str, dict] = OrderedDict()
_MAX_CACHE = 12

# Ground image registry: ground_id -> Path
_GROUNDS: dict[str, dict] = {}

# Batch jobs registry
_BATCH_LOCK = threading.Lock()
_BATCH_JOBS: dict[str, dict] = {}


def _detect_hardware() -> dict:
    has_cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else None
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
        if has_cuda
        else 0.0
    )
    cpu_cores = os.cpu_count() or 4
    ram_gb = 0.0
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        ram_gb = round((pages * page_size) / (1024**3), 1)
    except Exception:
        if os.name == "nt":
            try:
                import ctypes

                class _MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                stat = _MEMORYSTATUSEX()
                stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                    ram_gb = round(stat.ullTotalPhys / (1024**3), 1)
            except Exception:
                pass

    if has_cuda and vram_gb >= 15.0:
        rec = "high"
    elif has_cuda and vram_gb >= 5.5:
        rec = "balanced"
    else:
        rec = "preview"

    presets = {
        "preview": {
            "label": "极速预览",
            "desc": "低网格秒级换种子，适合轻薄本 / 核显快速构图试错",
            "nx": 256,
            "ny": 192,
            "nz": 32,
            "dx": 32.0,
            "webglQuality": 1.05,
        },
        "balanced": {
            "label": "标准交互",
            "desc": "清晰三维体积与细节微结构，适合主流独显或高核 CPU",
            "nx": 512,
            "ny": 384,
            "nz": 48,
            "dx": 20.0,
            "webglQuality": 0.72,
        },
        "high": {
            "label": "高精度实时",
            "desc": "高密度体素网格与精细步进，适合 12GB+ 独显",
            "nx": 768,
            "ny": 576,
            "nz": 64,
            "dx": 16.0,
            "webglQuality": 0.56,
        },
        "offline_ultra": {
            "label": "离线高性能合成",
            "desc": "无损 float32 体积 + 3 阶多次散射离线渲染，解除线程限制",
            "nx": 768,
            "ny": 576,
            "nz": 64,
            "dx": 16.0,
            "webglQuality": 0.50,
            "offline": True,
        },
    }
    return {
        "device": "cuda" if has_cuda else "cpu",
        "cuda": has_cuda,
        "gpuName": gpu_name,
        "vramGb": vram_gb,
        "cpuCores": cpu_cores,
        "ramGb": ram_gb,
        "recommended": rec,
        "presets": presets,
    }


def _catalog() -> list[dict]:
    groups = [
        ("混合薄雾与厚云（耦合配方）", [k for k in MIXED_RECIPES]),
        ("贴地薄雾与区域霾", [k for k in CLOUD_TYPES if k in GROUND_KINDS]),
        ("对流积云与云街", [k for k in CLOUD_TYPES if k in CONVECTIVE_KINDS or k in ("wispy", "floccus")]),
        ("层积云家族与层云", [k for k in CLOUD_TYPES if k in STRATOCUMULUS_KINDS or k in ("stratus", "altostratus", "altocumulus")]),
        ("高空薄幕、波状与卷云", [k for k in CLOUD_TYPES if k in ICE_KINDS or k in WAVE_KINDS or k in ("thin", "veil", "ribbon")]),
    ]
    out = []
    for title, keys in groups:
        seen = []
        for k in keys:
            if k not in seen:
                seen.append(k)
        out.append({
            "group": title,
            "items": [{"id": k, "label": TYPE_LABELS.get(k, k)} for k in seen],
        })
    return out


def _register_builtin_grounds():
    clear_dir = REPO_ROOT / "examples" / "clear"
    if not clear_dir.exists():
        return
    for img_path in sorted(clear_dir.iterdir()):
        if img_path.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff") and img_path.is_file():
            gid = f"sample_{img_path.stem}"
            if gid not in _GROUNDS:
                try:
                    with Image.open(img_path) as im:
                        w, h = im.size
                    _GROUNDS[gid] = {"id": gid, "name": img_path.name, "path": img_path, "width": w, "height": h, "builtin": True}
                except Exception:
                    pass


_register_builtin_grounds()


def _validate_cloud_type(ct: str) -> str:
    ct = ct.strip()
    if ct in CLOUD_TYPES or ct in MIXED_RECIPES:
        return ct
    if "+" in ct:
        parse_custom_recipe(ct)
        return ct
    raise ValueError(f"不支持的云型或配方: {ct}")


class GenerateRequest(BaseModel):
    cloudType: str = "thin_cumulus"
    seed: int = 2035
    amount: float = Field(0.50, ge=0.05, le=0.98)
    perfPreset: str = "preview"
    nx: int | None = None
    ny: int | None = None
    nz: int | None = None
    dx: float | None = None
    targetFraction: float | None = None
    rollAmp: float = 1.0
    intermittency: float = 0.72
    groundId: str | None = None
    threads: int = 0


class ExportStillRequest(BaseModel):
    volumeId: str
    view: dict | None = None
    preset: str = "oblique"
    width: int = Field(1920, ge=320, le=4096)
    height: int = Field(1080, ge=240, le=4096)
    orders: int = Field(3, ge=1, le=3)
    stepM: float = 0.0
    groundId: str | None = None


class ExportHtmlRequest(BaseModel):
    volumeId: str
    groundId: str | None = None


class BatchRequest(BaseModel):
    mode: str = Field("2d_nadir", description="2d_nadir (cloudsim_v5) | 3d_volume (street3d)")
    inputDir: str = "examples/clear"
    outputDir: str = "output/studio_batch"
    recipes: list[str] = Field(default_factory=lambda: ["thin_cumulus", "haze_cumulus_cirrus", "mist_broken_sc_cirrus"])
    variantsPerImage: int = Field(1, ge=1, le=20)
    seedStart: int = 2035
    amountMin: float = Field(0.35, ge=0.05, le=0.95)
    amountMax: float = Field(0.70, ge=0.05, le=0.98)
    perfPreset: str = "balanced"
    labels: str = "train"
    auditRays: int = Field(0, ge=0, le=128)
    resumeSkip: bool = True
    renderStill: bool = True
    stillWidth: int = 1280
    stillHeight: int = 720


@app.get("/", response_class=HTMLResponse)
def index():
    """Serve viewer.html in Studio mode (ready for live interactive generation)."""
    hw = _detect_hardware()
    studio_scene = {
        "studioMode": True,
        "nx": 256,
        "ny": 192,
        "nz": 32,
        "dx": 32.0,
        "dz": 20.0,
        "base": 480.0,
        "depth": 640.0,
        "lx": 256 * 32.0,
        "ly": 192 * 32.0,
        "spacing": 2304.0,
        "scale": 0.22,
        "seed": 2035,
        "cloudType": "thin_cumulus",
        "title": "PhyCloud Studio",
        "isFog": False,
        "hasThinChannel": False,
        "scaleThin": 0.0,
        "tint": [1.0, 0.996, 0.99],
        "thinTint": [0.90, 0.94, 0.99],
        "defaultVertScale": 1.0,
        "fraction": 0.0,
        "tauMean": 0.0,
        "pitchSpectrum": 2304.0,
        "betaMax": 0.0,
        "cfg": {"wind_speed": 6.0, "cloud_amount": 0.50},
        "hardware": hw,
    }
    template = (ROOT / "viewer.html").read_text(encoding="utf-8")
    html = (
        template.replace("__APP__", (ROOT / "app.js").read_text(encoding="utf-8"))
        .replace("__FRAG__", (ROOT / "volume.glsl").read_text(encoding="utf-8"))
        .replace("__GROUND_DATA__", "")
        .replace("__THIN_DATA__", "")
        .replace("__FIELD_DATA__", "")
        .replace("__SCENE_JSON__", json.dumps(studio_scene, ensure_ascii=False))
    )
    return HTMLResponse(html)


@app.get("/api/system")
def api_system():
    _register_builtin_grounds()
    return {
        "hardware": _detect_hardware(),
        "catalog": _catalog(),
        "grounds": [
            {"id": g["id"], "name": g["name"], "width": g["width"], "height": g["height"], "builtin": g.get("builtin", False)}
            for g in _GROUNDS.values()
        ],
    }


@app.post("/api/upload-ground")
async def api_upload_ground(file: UploadFile = File(...)):
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "上传文件为空")
    try:
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        w, h = im.size
    except Exception as exc:
        raise HTTPException(400, f"无法解析图像文件: {exc}")
    gid = f"up_{uuid.uuid4().hex[:10]}"
    safe_name = Path(file.filename or "ground.png").name
    dest = UPLOAD_DIR / f"{gid}_{safe_name}"
    if dest.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
        dest = dest.with_suffix(".png")
    im.save(dest)
    _GROUNDS[gid] = {"id": gid, "name": safe_name, "path": dest, "width": w, "height": h, "builtin": False}
    preview_b64 = _encode_ground(dest, w, h)
    return {"id": gid, "name": safe_name, "width": w, "height": h, "preview": "data:image/jpeg;base64," + preview_b64}


@app.get("/api/ground/{ground_id}")
def api_get_ground(ground_id: str, nx: int = 512, ny: int = 384):
    g = _GROUNDS.get(ground_id)
    if not g:
        raise HTTPException(404, "底图不存在")
    b64 = _encode_ground(g["path"], nx, ny)
    return {"id": ground_id, "name": g["name"], "dataUrl": "data:image/jpeg;base64," + b64}


@app.post("/api/generate")
def api_generate(req: GenerateRequest):
    try:
        ct = _validate_cloud_type(req.cloudType)
    except ValueError as exc:
        raise HTTPException(400, str(exc))

    hw = _detect_hardware()
    preset_cfg = hw["presets"].get(req.perfPreset, hw["presets"]["preview"])
    nx = int(req.nx or preset_cfg["nx"])
    ny = int(req.ny or preset_cfg["ny"])
    nz = int(req.nz or preset_cfg["nz"])
    dx = float(req.dx or preset_cfg["dx"])

    # Match uploaded ground aspect ratio when grid not explicitly overridden
    if req.groundId and req.groundId in _GROUNDS and req.nx is None and req.ny is None:
        g = _GROUNDS[req.groundId]
        ar = max(0.5, min(2.0, g["width"] / max(1, g["height"])))
        ny = max(64, int(round(nx / ar)) // 8 * 8)

    if req.threads > 0:
        torch.set_num_threads(req.threads)

    device = hw["device"]
    t0 = time.perf_counter()
    data, cfg, p, base, depth, nz_use, ds_use, layer_list, beta_thin = generate(
        req.seed,
        device,
        req.amount,
        roll=req.rollAmp > 0.0,
        cloud_type=ct,
        nx=nx,
        ny=ny,
        nz=nz,
        ds=dx,
        roll_amp=req.rollAmp,
        intermittency=req.intermittency,
        target_fraction=req.targetFraction,
    )
    meta = describe(
        data,
        cfg,
        p,
        roll=req.rollAmp > 0.0,
        cloud_type=ct,
        base=base,
        depth=depth,
        ds=ds_use,
        roll_amp=req.rollAmp,
        intermittency=req.intermittency,
        layer_list=layer_list,
        beta_thin=beta_thin,
    )
    field_gz, thin_gz = encode_volume_buffers(data, meta, beta_thin=beta_thin, compresslevel=4)
    elapsed = round(time.perf_counter() - t0, 2)

    vol_id = uuid.uuid4().hex[:12]
    meta["volumeId"] = vol_id
    meta["studioMode"] = True
    meta["elapsedSec"] = elapsed
    meta["perfPreset"] = req.perfPreset

    with _VOL_LOCK:
        _VOL_CACHE[vol_id] = {
            "beta": data,
            "beta_thin": beta_thin,
            "meta": meta,
            "field_gz": field_gz,
            "thin_gz": thin_gz,
        }
        while len(_VOL_CACHE) > _MAX_CACHE:
            _VOL_CACHE.popitem(last=False)

    ground_url = None
    if req.groundId and req.groundId in _GROUNDS:
        ground_url = "data:image/jpeg;base64," + _encode_ground(_GROUNDS[req.groundId]["path"], meta["nx"], meta["ny"])

    return {
        "volumeId": vol_id,
        "meta": meta,
        "elapsedSec": elapsed,
        "hasThin": bool(thin_gz),
        "groundDataUrl": ground_url,
    }


@app.get("/api/volume/{vol_id}/field")
def api_volume_field(vol_id: str):
    with _VOL_LOCK:
        item = _VOL_CACHE.get(vol_id)
    if not item:
        raise HTTPException(404, "体数据已过期，请重新生成")
    return Response(content=item["field_gz"], media_type="application/octet-stream")


@app.get("/api/volume/{vol_id}/thin")
def api_volume_thin(vol_id: str):
    with _VOL_LOCK:
        item = _VOL_CACHE.get(vol_id)
    if not item or not item["thin_gz"]:
        raise HTTPException(404, "无薄雾通道")
    return Response(content=item["thin_gz"], media_type="application/octet-stream")


@app.post("/api/export/still")
def api_export_still(req: ExportStillRequest):
    with _VOL_LOCK:
        item = _VOL_CACHE.get(req.volumeId)
    if not item:
        raise HTTPException(404, "体数据已过期，请重新生成")

    hw = _detect_hardware()
    device = hw["device"]
    beta = torch.from_numpy(np.asarray(item["beta"], dtype=np.float32)).to(device)
    meta = item["meta"]
    if req.view:
        view = dict(req.view)
        view["width"] = req.width
        view["height"] = req.height
    else:
        view = preset_view(meta, req.preset, req.width, req.height, float(meta.get("defaultVertScale", 1.0)))

    ground_path = _GROUNDS[req.groundId]["path"] if (req.groundId and req.groundId in _GROUNDS) else None
    linear = render_still(
        beta,
        meta,
        view,
        step_m=req.stepM or None,
        n_orders=req.orders,
        ground_image=ground_path,
    )
    img = Image.fromarray(display_srgb(linear), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    fname = f"PhyCloudUltra_{meta.get('cloudType', 'cloud').replace('+', '_')}_{meta.get('seed', 0)}_{req.width}x{req.height}.png"
    return Response(
        content=buf.getvalue(),
        media_type="image/png",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.post("/api/export/html")
def api_export_html(req: ExportHtmlRequest):
    with _VOL_LOCK:
        item = _VOL_CACHE.get(req.volumeId)
    if not item:
        raise HTTPException(404, "体数据已过期，请重新生成")

    meta_copy = dict(item["meta"])
    meta_copy.pop("studioMode", None)
    meta_copy.pop("volumeId", None)
    meta_copy.pop("elapsedSec", None)
    meta_copy.pop("perfPreset", None)
    ground_path = _GROUNDS[req.groundId]["path"] if (req.groundId and req.groundId in _GROUNDS) else None
    out_path = EXPORT_DIR / f"PhyCloud3D_{meta_copy.get('cloudType', 'cloud').replace('+', '_')}_{meta_copy.get('seed', 0)}.html"
    pack(item["beta"], meta_copy, out_path, ground_image=ground_path, beta_thin=item["beta_thin"])
    return Response(
        content=out_path.read_bytes(),
        media_type="text/html; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{out_path.name}"'},
    )


def _run_batch_worker(job_id: str, req: BatchRequest):
    hw = _detect_hardware()
    device = hw["device"]
    in_dir = Path(req.inputDir)
    if not in_dir.is_absolute():
        in_dir = REPO_ROOT / in_dir
    out_dir = Path(req.outputDir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    images = (
        [x for x in sorted(in_dir.iterdir()) if x.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff") and x.is_file()]
        if in_dir.is_dir()
        else ([in_dir] if in_dir.is_file() else [])
    )
    tasks = []
    rng = np.random.default_rng(req.seedStart)
    for img_path in images:
        for v_idx in range(req.variantsPerImage):
            recipe = req.recipes[(len(tasks)) % len(req.recipes)]
            salt = hashlib.blake2b(f"{img_path.name}:{v_idx}:{recipe}".encode(), digest_size=4).digest()
            seed = int((req.seedStart + int.from_bytes(salt, "little")) % (2**31 - 1))
            amt = float(rng.uniform(req.amountMin, max(req.amountMin + 0.01, req.amountMax)))
            tasks.append((img_path, recipe, v_idx, seed, amt))

    with _BATCH_LOCK:
        _BATCH_JOBS[job_id]["total"] = len(tasks)
        _BATCH_JOBS[job_id]["status"] = "running"

    preset_cfg = hw["presets"].get(req.perfPreset, hw["presets"]["balanced"])
    t_start = time.perf_counter()

    for idx, (img_path, recipe, v_idx, seed, amt) in enumerate(tasks):
        with _BATCH_LOCK:
            if _BATCH_JOBS[job_id]["cancel"]:
                _BATCH_JOBS[job_id]["status"] = "cancelled"
                return
            _BATCH_JOBS[job_id]["current"] = f"{img_path.name} · {recipe} (seed {seed})"

        try:
            if req.mode == "2d_nadir":
                var_out = out_dir / f"v{v_idx:02d}"
                safe_name = recipe.replace("+", "__").replace("=", "_")
                scene_json = var_out / img_path.stem / safe_name / "scene.json"
                if req.resumeSkip and scene_json.exists():
                    with _BATCH_LOCK:
                        _BATCH_JOBS[job_id]["skipped"] += 1
                        _BATCH_JOBS[job_id]["done"] += 1
                    continue
                cfg = Scene(seed=seed, cloud_amount=amt, wind_deg=float(rng.uniform(0.0, 360.0)))
                render_case(img_path, recipe, cfg, var_out, device, labels=req.labels, audit=req.auditRays)
                preview_file = var_out / img_path.stem / safe_name / "cloudy.png"
            else:
                case_dir = out_dir / f"{img_path.stem}_{recipe.replace('+', '_')}_s{seed}"
                if req.resumeSkip and (case_dir / "streets.npz").exists():
                    with _BATCH_LOCK:
                        _BATCH_JOBS[job_id]["skipped"] += 1
                        _BATCH_JOBS[job_id]["done"] += 1
                    continue
                case_dir.mkdir(parents=True, exist_ok=True)
                data, cfg, p, base, depth, nz_use, ds_use, layer_list, beta_thin = generate(
                    seed,
                    device,
                    amt,
                    cloud_type=recipe,
                    nx=preset_cfg["nx"],
                    ny=preset_cfg["ny"],
                    nz=preset_cfg["nz"],
                    ds=preset_cfg["dx"],
                )
                meta = describe(
                    data, cfg, p, roll=True, cloud_type=recipe, base=base, depth=depth, ds=ds_use,
                    layer_list=layer_list, beta_thin=beta_thin,
                )
                save_kw = {"beta": data, "metadata": json.dumps(meta, ensure_ascii=False)}
                if beta_thin is not None:
                    save_kw["beta_thin"] = beta_thin
                np.savez_compressed(case_dir / "streets.npz", **save_kw)
                if req.labels != "none":
                    lbl = compute_direct_labels(data, meta, 38.0, 335.0)
                    lmeta = dict(meta, elevation_deg=38.0, azimuth_deg=335.0, height_threshold_m_inverse=0.001)
                    np.savez_compressed(case_dir / "direct_labels.npz", metadata=json.dumps(lmeta, ensure_ascii=False), **lbl)
                preview_file = None
                if req.renderStill:
                    v = preset_view(meta, "top", req.stillWidth, req.stillHeight, float(meta.get("defaultVertScale", 1.0)))
                    lin = render_still(torch.from_numpy(data).to(device), meta, v, ground_image=img_path)
                    preview_file = case_dir / "still_top.png"
                    Image.fromarray(display_srgb(lin), mode="RGB").save(preview_file)

            thumb_b64 = None
            if preview_file and preview_file.exists():
                with Image.open(preview_file) as im:
                    im.thumbnail((256, 256))
                    b = io.BytesIO()
                    im.save(b, format="JPEG", quality=78)
                    thumb_b64 = "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode("ascii")

            with _BATCH_LOCK:
                job = _BATCH_JOBS[job_id]
                job["done"] += 1
                job["elapsedSec"] = round(time.perf_counter() - t_start, 1)
                if thumb_b64:
                    job["samples"].append({"label": f"{img_path.stem} · {recipe}", "seed": seed, "thumb": thumb_b64})
                    if len(job["samples"]) > 8:
                        job["samples"] = job["samples"][-8:]
        except Exception as exc:
            with _BATCH_LOCK:
                job = _BATCH_JOBS[job_id]
                job["failed"] += 1
                job["done"] += 1
                job["errors"].append(f"{img_path.name} ({recipe}): {exc}")

    with _BATCH_LOCK:
        _BATCH_JOBS[job_id]["status"] = "completed"
        _BATCH_JOBS[job_id]["elapsedSec"] = round(time.perf_counter() - t_start, 1)


@app.post("/api/batch/start")
def api_batch_start(req: BatchRequest):
    if not req.recipes:
        raise HTTPException(400, "请至少选择一个云型或混合配方")
    for r in req.recipes:
        try:
            _validate_cloud_type(r)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
    job_id = uuid.uuid4().hex[:10]
    with _BATCH_LOCK:
        _BATCH_JOBS[job_id] = {
            "id": job_id,
            "status": "queued",
            "total": 0,
            "done": 0,
            "skipped": 0,
            "failed": 0,
            "elapsedSec": 0.0,
            "current": "",
            "cancel": False,
            "errors": [],
            "samples": [],
            "outputDir": req.outputDir,
        }
    t = threading.Thread(target=_run_batch_worker, args=(job_id, req), daemon=True)
    t.start()
    return {"jobId": job_id}


@app.get("/api/batch/{job_id}")
def api_batch_status(job_id: str):
    with _BATCH_LOCK:
        job = _BATCH_JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "批量任务不存在")
        return dict(job)


@app.post("/api/batch/{job_id}/cancel")
def api_batch_cancel(job_id: str):
    with _BATCH_LOCK:
        job = _BATCH_JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "批量任务不存在")
        job["cancel"] = True
        return {"ok": True}


def main():
    parser = argparse.ArgumentParser(description="Launch PhyCloud Studio interactive & batch server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    print(f"PhyCloud Studio v9.0 running at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
