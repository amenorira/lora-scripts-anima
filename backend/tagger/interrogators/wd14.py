"""SmilingWolf WD 系列打标器（wd-eva02-large-tagger-v3 / wd-vit-large-tagger-v3 等）。

模型约定（来自作者公开的参考实现与模型卡）：
- 输入为 BGR float32、0-255 不归一化、白色补齐方形后缩放到模型要求边长
- 输出前 4 个神经元是 rating（general/sensitive/questionable/explicit），
  其余按 selected_tags.csv 顺序对齐为一般标签
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image

from backend.log import log
from backend.tagger import image_prep
from backend.tagger.interrogators.base import (
    Interrogator,
    active_onnx_device_label,
    create_onnx_session,
)
from backend.tagger.registry import tagger_hub_download

# rating 神经元固定在输出头部
_RATING_COUNT = 4


class WaifuDiffusionInterrogator(Interrogator):
    def __init__(
            self,
            name: str,
            model_path: str = 'model.onnx',
            tags_path: str = 'selected_tags.csv',
            **kwargs
    ) -> None:
        super().__init__(name)
        self.model_path = model_path
        self.tags_path = tags_path
        self.kwargs = kwargs

    def download(self) -> Tuple[Path, Path]:
        repo_id = self.kwargs['repo_id']
        cache_dir = self.kwargs.get('cache_dir')
        log.info(f"Loading {self.name} model file from {repo_id} / 正在加载模型")
        model_file = Path(tagger_hub_download(
            repo_id=repo_id, filename=self.model_path, cache_dir=cache_dir))
        tags_file = Path(tagger_hub_download(
            repo_id=repo_id, filename=self.tags_path, cache_dir=cache_dir))
        return model_file, tags_file

    def load(self) -> None:
        model_file, tags_file = self.download()
        with open(tags_file, "r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if "name" not in (reader.fieldnames or ()):
                raise ValueError(f"WD14 tags CSV missing 'name' column: {tags_file}")
            tag_names = [
                row["name"]
                for row in reader
                if any((value or "").strip() for value in row.values())
            ]
        if len(tag_names) < _RATING_COUNT or any(not isinstance(n, str) or not n for n in tag_names):
            raise ValueError(f"WD14 tags CSV is invalid or incomplete: {tags_file}")

        session = create_onnx_session(model_file)
        output_shape = session.get_outputs()[0].shape
        if output_shape and isinstance(output_shape[-1], int) and output_shape[-1] > 0 and output_shape[-1] != len(tag_names):
            raise ValueError(
                f"WD14 output dimension {output_shape[-1]} does not match {len(tag_names)} tags"
            )
        self.tags = tag_names
        self.model = session

        device = active_onnx_device_label(self.model)
        log.info(f'Loaded {self.name} model from {model_file} (device: {device}) / 模型加载完成')
        if device == "CPU":
            log.info('  ⚠ GPU inference not enabled, fell back to CPU. Check ONNX Runtime GPU/DirectML/ROCm provider installation to enable acceleration. / 未启用 GPU 推理，已回退 CPU。如需加速，请检查对应 GPU 后端的 ONNX Runtime 加速组件安装。')

    def interrogate(
            self,
            image: Image
    ) -> Dict[str, List[Tuple[str, float]]]:
        import numpy as np

        if getattr(self, "model", None) is None:
            self.load()

        input_shape = self.model.get_inputs()[0].shape
        target_size = input_shape[1]

        # 白底化 + 补方形 + 缩放，然后 RGB → BGR 的 float32 批次张量
        prepared = image_prep.prepare_square(image, target_size)
        tensor = np.asarray(prepared, dtype=np.float32)[:, :, ::-1]
        tensor = np.expand_dims(tensor, 0)

        input_name = self.model.get_inputs()[0].name
        output_name = self.model.get_outputs()[0].name
        confidences = self.model.run([output_name], {input_name: tensor})[0]

        tag_names = self.tags
        scores = confidences[0].tolist()
        return {
            "rating": list(dict(zip(tag_names[:_RATING_COUNT], scores[:_RATING_COUNT], strict=True)).items()),
            "general": list(dict(zip(tag_names[_RATING_COUNT:], scores[_RATING_COUNT:], strict=True)).items()),
            "character": [],
            "copyright": [],
            "artist": [],
            "meta": [],
            "quality": [],
            "model": [],
        }
