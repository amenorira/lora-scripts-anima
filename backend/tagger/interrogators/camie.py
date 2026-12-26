"""
Camie Tagger v2 interrogator — ViT-based anime image tagging model.

Model: Camais03/camie-tagger-v2
Architecture: ViT backbone + cross-attention refinement pipeline
Categories: general, character, copyright, artist, meta, year, rating
Tags: ~70,527
Input: 512×512 RGB, ImageNet normalization
Output: dual (initial + refined logits), we use refined
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image

from backend.tagger.interrogators.base import (
    Interrogator,
    active_onnx_device_label,
    create_onnx_session,
    ranked_tags,
)
from backend.tagger.registry import tagger_hub_download
from backend.log import log

_CATEGORIES = ("rating", "general", "character", "copyright", "artist", "meta", "year")
_NORM: Tuple[Any, Any] | None = None


class CamieTaggerInterrogator(Interrogator):
    """Interrogator for Camais03/camie-tagger-v2 ONNX model."""

    def __init__(
            self,
            name: str,
            model_filename: str = "camie-tagger-v2.onnx",
            metadata_filename: str = "camie-tagger-v2-metadata.json",
            **kwargs
    ) -> None:
        super().__init__(name)
        self.model_filename = model_filename
        self.metadata_filename = metadata_filename
        self.kwargs = kwargs
        self._category_entries: dict[str, tuple[Any, list[str]]] | None = None
        self._category_entries_source: Tuple[Any, Any] | None = None

    def download(self) -> Tuple[Path, Path]:
        repo_id = self.kwargs.get("repo_id", "Camais03/camie-tagger-v2")
        cache_dir = self.kwargs.get("cache_dir", None)
        log.info(f"Loading {self.name} model from {repo_id} / 正在加载模型")

        model_path = Path(tagger_hub_download(
            repo_id=repo_id,
            filename=self.model_filename,
            cache_dir=cache_dir,
        ))
        metadata_path = Path(tagger_hub_download(
            repo_id=repo_id,
            filename=self.metadata_filename,
            cache_dir=cache_dir,
        ))
        return model_path, metadata_path

    def load(self) -> None:
        model_path, metadata_path = self.download()

        self.model = create_onnx_session(model_path)

        device = active_onnx_device_label(self.model)
        print(f"Loaded {self.name} model from {model_path} (device: {device}) / 模型加载完成")
        if device == "CPU":
            print("  ⚠ GPU inference not enabled, fell back to CPU. Check ONNX Runtime GPU/DirectML/ROCm provider installation to enable acceleration. / 未启用 GPU 推理，已回退 CPU。如需加速，请检查对应 GPU 后端的 ONNX Runtime 加速组件安装。")

        # ── Parse metadata JSON ──────────────────────────────
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        # Camie v2 metadata 嵌套结构: dataset_info.tag_mapping.idx_to_tag / tag_to_category
        dataset_info = metadata.get("dataset_info", metadata)
        tag_mapping = dataset_info.get("tag_mapping", dataset_info)

        self.idx_to_tag = tag_mapping.get("idx_to_tag", {})
        self.tag_to_category = tag_mapping.get("tag_to_category", {})
        self._build_category_entries()

        # 读取图像尺寸
        model_info = metadata.get("model_info", {})
        self.img_size = model_info.get("img_size", 512)

        total_tags = dataset_info.get("total_tags", len(self.idx_to_tag))
        print(
            f"  Tags: {total_tags}, "
            f"Categories: {len(set(self.tag_to_category.values()))}, "
            f"Image size: {self.img_size} / 标签 {total_tags} 个，"
            f"分类 {len(set(self.tag_to_category.values()))} 类，图像尺寸 {self.img_size}"
        )

    def _build_category_entries(self) -> dict[str, tuple[Any, list[str]]]:
        import numpy as np

        idx_to_tag = getattr(self, "idx_to_tag", {})
        tag_to_category = getattr(self, "tag_to_category", {})
        indices_set: set[int] = set()
        for key in idx_to_tag:
            if isinstance(key, int) and not isinstance(key, bool):
                if key >= 0:
                    indices_set.add(key)
            elif isinstance(key, str) and key.isascii() and key.isdigit():
                idx = int(key)
                if str(idx) == key:
                    indices_set.add(idx)

        buckets: Dict[str, Tuple[List[int], List[str]]] = {
            cat: ([], []) for cat in _CATEGORIES
        }
        for idx in sorted(indices_set):
            tag_name = idx_to_tag.get(str(idx))
            if tag_name is None:
                tag_name = idx_to_tag.get(idx)
            if tag_name is None:
                continue
            category = tag_to_category.get(tag_name, "general")
            if category not in buckets:
                category = "general"
            cat_indices, cat_names = buckets[category]
            cat_indices.append(idx)
            cat_names.append(tag_name)

        self._category_entries = {cat: (np.asarray(ids, dtype=np.intp), names) for cat, (ids, names) in buckets.items()}
        self._category_entries_source = (idx_to_tag, tag_to_category)
        return self._category_entries

    def unload(self) -> bool:
        self._category_entries = None
        self._category_entries_source = None
        return super().unload()

    def preprocess_image(self, image: Image.Image) -> Any:
        """
        Camie v2 预处理：
        - 转 RGB
        - 等比缩放保持宽高比，短边填到 img_size
        - 填充色使用 ImageNet 均值 (124, 116, 104)
        - ImageNet 归一化: mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]
        - 输出 CHW 格式，加 batch 维度
        """
        global _NORM
        import numpy as np
        norm = _NORM
        if norm is None:
            norm = (
                np.array([0.485, 0.456, 0.406], dtype=np.float32),
                np.array([0.229, 0.224, 0.225], dtype=np.float32),
            )
            _NORM = norm
        mean, std = norm

        image = image.convert("RGB")
        w, h = image.size
        size = self.img_size
        ratio = w / h

        if ratio > 1:
            new_w = size
            new_h = int(size / ratio)
        else:
            new_h = size
            new_w = int(size * ratio)

        image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)

        # 用 ImageNet 均值做填充色
        pad_color = (124, 116, 104)
        new_image = Image.new("RGB", (size, size), pad_color)
        paste_x = (size - new_w) // 2
        paste_y = (size - new_h) // 2
        new_image.paste(image, (paste_x, paste_y))

        # 转 numpy 并原地归一化
        data = np.array(new_image, dtype=np.float32)
        data /= 255.0
        data -= mean
        data /= std

        # HWC → CHW，加 batch 维度
        return data.transpose(2, 0, 1)[np.newaxis, :]

    def interrogate(
            self,
            image: Image, *, min_score: float | None = None,
    ) -> Dict[str, List[Tuple[str, float]]]:
        """推理并返回分类标签。"""

        import numpy as np
        if not hasattr(self, "model") or self.model is None:
            self.load()

        input_tensor = self.preprocess_image(image)
        input_name = self.model.get_inputs()[0].name

        outputs = self.model.run(None, {input_name: input_tensor})

        # 双输出模型: outputs[0]=initial, outputs[1]=refined, outputs[2]=candidates
        if len(outputs) >= 2:
            logits = outputs[1]  # 使用 refined predictions
        else:
            logits = outputs[0]

        # sigmoid
        def stable_sigmoid(x):
            return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

        probs = stable_sigmoid(logits[0])  # shape: (num_tags,)

        cached_source = getattr(self, "_category_entries_source", None)
        category_entries = getattr(self, "_category_entries", None)
        if (
            category_entries is None
            or cached_source is None
            or cached_source[0] is not self.idx_to_tag
            or cached_source[1] is not self.tag_to_category
        ):
            category_entries = self._build_category_entries()

        # ── 按分类组织标签 ──────────────────────────────────
        result: Dict[str, List[Tuple[str, float]]] = {}
        for cat, (indices, tag_names) in category_entries.items():
            # The cached indices are sorted and nonnegative, even for sparse mappings.
            valid = indices[:indices.searchsorted(len(probs))]
            result[cat] = ranked_tags(tag_names, probs[valid], min_score)

        return result
