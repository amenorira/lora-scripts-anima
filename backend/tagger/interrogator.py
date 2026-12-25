"""传统批量打标流水线（本地模型）。

保留 /interrogate 的独立输出目录、原始置信度和冲突处理。
工作区打标（workspace.py）与本模块共享 available_interrogators 和推理锁。
"""
from __future__ import annotations

import os
import re
import threading
from collections import deque
from glob import glob
from pathlib import Path
from typing import TYPE_CHECKING

from backend.constants import HF_CACHE_DIR
from backend.log import log
from backend.tasks import gpu_inference_lock  # noqa: F401  （对外再导出，保持兼容）
from backend.tagger.registry import DEFAULT_MODEL_ID, MODEL_SPEC_BY_ID
from backend.tagger.workspace_state import _MAX_LOGS
from backend.utils.file_io import atomic_write_text, atomic_write_json, read_text
from backend.tagger.interrogators.base import Interrogator  # noqa: F401  （对外再导出）
from backend.tagger.interrogators.camie import CamieTaggerInterrogator
from backend.tagger.interrogators.cl import CLTaggerInterrogator
from backend.tagger.interrogators.wd14 import WaifuDiffusionInterrogator
from backend.tagger.interrogators.pixai import PixAITaggerInterrogator

if TYPE_CHECKING:
    from backend.server.models import TaggerInterrogateRequest

# 所有打标模型统一下载到项目 huggingface/ 目录
_HF_CACHE = str(HF_CACHE_DIR)

available_interrogators = {
    'pixai-tagger-v1.0': PixAITaggerInterrogator('pixai-tagger-v1.0', cache_dir=_HF_CACHE),
    'wd-eva02-large-tagger-v3': WaifuDiffusionInterrogator(
        'wd-eva02-large-tagger-v3',
        repo_id='SmilingWolf/wd-eva02-large-tagger-v3',
        cache_dir=_HF_CACHE,
    ),
    'wd-vit-large-tagger-v3': WaifuDiffusionInterrogator(
        'wd-vit-large-tagger-v3',
        repo_id='SmilingWolf/wd-vit-large-tagger-v3',
        cache_dir=_HF_CACHE,
    ),
    'cl_tagger_1_02': CLTaggerInterrogator(
        'cl_tagger_1_02',
        repo_id='cella110n/cl_tagger',
        model_path='cl_tagger_1_02/model.onnx',
        tag_mapping_path='cl_tagger_1_02/tag_mapping.json',
        cache_dir=_HF_CACHE,
    ),
    'camie-tagger-v2': CamieTaggerInterrogator(
        'camie-tagger-v2',
        repo_id='Camais03/camie-tagger-v2',
        model_filename='camie-tagger-v2.onnx',
        metadata_filename='camie-tagger-v2-metadata.json',
        cache_dir=_HF_CACHE,
    ),
}


def split_str(s: str, separator: str = ',') -> list[str]:
    """逗号串 → 去空白后的非空项列表。"""
    return list(filter(None, map(str.strip, s.split(separator))))


def _expand_input(pattern: str, recursive: bool) -> tuple[str | None, list[Path]]:
    """规范化 glob 模式并展开为图片路径列表；返回 (基准目录, 路径表)。

    基准目录用于把子目录结构镜像到输出目录；输入不是目录时返回 (None, [])。
    """
    if not pattern.endswith("*"):
        if not os.path.isdir(pattern):
            return None, []
        if not pattern.endswith(os.sep):
            pattern += os.sep
        pattern += "*"
    if recursive:
        pattern += "*"

    head = re.split(r"[*?]", pattern, maxsplit=1)[0].rstrip(os.sep) or os.sep
    base_dir = head if os.path.isdir(head) else os.path.dirname(head)
    if not base_dir or not os.path.isdir(base_dir):
        return None, []

    # 注意要在打开图片后再取 registered_extensions：过早调用只能拿到 PNG
    from PIL import Image

    openable = {ext for ext, fmt in Image.registered_extensions().items() if fmt in Image.OPEN}
    paths = [
        Path(p) for p in glob(pattern, recursive=recursive)
        if Path(p).suffix.lower() in openable
    ]
    return base_dir, paths


def _output_path_for(image_path: Path, base_dir: str, out_root: str) -> Path:
    root = Path(out_root or base_dir)
    try:
        root /= image_path.parent.relative_to(base_dir)
    except ValueError:
        pass
    return root / f"{image_path.stem}.txt"


def _write_caption(output: Path, caption: str, req: TaggerInterrogateRequest) -> None:
    conflict = req.batch_output_action_on_conflict
    if conflict != "copy" and output.is_file():
        existing = read_text(output, errors="ignore").strip()
        # The legacy endpoint, unlike the workspace, puts generated tags first for prepend.
        parts = (caption, existing) if conflict == "prepend" else (existing, caption)
        caption = ", ".join(filter(None, parts))
    if req.batch_remove_duplicated_tag:
        caption = ", ".join(dict.fromkeys(split_str(caption)))
    atomic_write_text(output, caption)


class LegacyBatch:
    """One job owned by the direct Tagger claim. Realtime owns completed snapshots."""

    def __init__(self):
        self.lock = threading.Lock()
        self.state = dict(status="running", current=0, total=0, current_file="")
        self.logs = deque(maxlen=_MAX_LOGS)

    def snapshot(self):
        with self.lock:
            return {**self.state, "logs": list(self.logs)}

    def cancel(self):
        with self.lock:
            if self.state["status"] == "running":
                self.state["status"] = "cancelling"
                self.logs.append("Cancellation requested by user")

    def run(self, req: TaggerInterrogateRequest):
        model = available_interrogators.get(req.interrogator_model) or available_interrogators[DEFAULT_MODEL_ID]
        try:
            try:
                self._process(req, model)
            finally:
                model.unload()
        except Exception as exc:
            log.exception("Batch tagging failed / 批量打标失败")
            with self.lock:
                self.state.update(status="error", error_detail=str(exc))
        else:
            with self.lock:
                self.state["status"] = "cancelled" if self.state["status"] == "cancelling" else "done"

    def _process(self, req: TaggerInterrogateRequest, model: Interrogator):
        from PIL import Image, UnidentifiedImageError

        base_dir, paths = _expand_input(req.path, req.batch_input_recursive)
        if base_dir is None:
            raise ValueError("input path is not a directory / 输入路径不是目录")
        explicit = {"threshold", "character_threshold"} & req.model_fields_set
        spec = MODEL_SPEC_BY_ID[model.name]
        thresholds = {} if explicit else dict(spec.threshold_presets.get("macro", {}))
        thresholds.update(req.category_thresholds or {})
        options = (
            req.threshold, req.character_threshold, thresholds, req.add_rating_tag, req.add_model_tag,
            split_str(req.additional_tags), split_str(req.exclude_tags), req.sort_by_alphabetical_order,
            req.add_confident_as_weight, req.replace_underscore, split_str(req.replace_underscore_excludes),
            req.escape_tag,
        )
        out_root = req.batch_output_dir.strip()
        with self.lock:
            self.state["total"] = len(paths)
            self.logs.append("Loading model (first use may download automatically)... / 正在加载模型（首次使用可能自动下载）……")

        for index, path in enumerate(paths, 1):
            with self.lock:
                if self.state["status"] == "cancelling":
                    break
                self.state["current_file"] = path.name
            try:
                output = _output_path_for(path, base_dir, out_root)
                if req.batch_output_action_on_conflict == "ignore" and output.is_file():
                    message = f"Skip (already exists) / 跳过（已存在）: {path.name}"
                else:
                    with Image.open(path) as image, gpu_inference_lock:
                        raw = model.interrogate(image)
                    tags = Interrogator.postprocess_tags(raw, *options)
                    if tags:
                        _write_caption(output, ", ".join(tags), req)
                        message = f"[{index}/{len(paths)}] {path.name}: {len(tags)} tags / {len(tags)} 个标签"
                    else:
                        message = f"Skip (no tags) / 未生成标签，已跳过标注写入: {path.name}"
                    if req.batch_output_save_json:
                        atomic_write_json(output.with_suffix(".json"), raw, indent=None, ensure_ascii=True)
            except UnidentifiedImageError:
                message = f"Skip (unsupported) / 跳过（格式不支持）: {path.name}"
            except Exception as exc:
                message = f"Error / 错误: {path.name}: {type(exc).__name__}: {str(exc)[:200]}"
                log.exception(message)
            with self.lock:
                self.state["current"] = index
                self.logs.append(message)
