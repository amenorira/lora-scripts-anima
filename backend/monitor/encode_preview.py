"""Encode literal GUI prompt text on CPU with the model-specific encoder."""
import json
import os
import sys
from pathlib import Path


def _encode_amecore_krea2(train_args: dict, texts: list[str], device) -> dict:
    import torch
    from amecore.models.krea2.encoder import load_qwen3_vl_conditioner

    text_encoder_path = train_args.get("text_encoder")
    if not text_encoder_path:
        raise ValueError("Krea 2 preview encoding requires text_encoder / 缺少 text_encoder 路径")
    conditioner = load_qwen3_vl_conditioner(
        text_encoder_path,
        dtype=torch.bfloat16,
        device=device,
        max_length=int(train_args.get("max_token_length") or 512),
        tokenizer_cache_dir=train_args.get("tokenizer_cache_dir"),
        disable_mmap=bool(train_args.get("disable_mmap_load_safetensors")),
        drop_vision=True,
    )
    outputs = {}
    with torch.no_grad():
        for text in texts:
            hiddens, mask = conditioner(text, compact=True)
            outputs[text] = [hiddens.detach().cpu(), mask.to(dtype=torch.int32).detach().cpu()]
    return outputs


_AMECORE_ENCODERS = {
    "krea2": _encode_amecore_krea2,
}


def main():
    root, name = Path(sys.argv[1]), sys.argv[2]
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    vendor = repo_root / "vendor" / "sd-scripts"
    sys.path.insert(0, str(vendor))
    sys.path.insert(0, str(vendor / "tools"))
    from library import sampling
    import torch

    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    payload = json.loads((root / "encode-request.json").read_text(encoding="utf-8"))
    cwd = manifest.get("cwd")
    if cwd and os.path.isdir(cwd):
        os.chdir(cwd)
    texts = list(dict.fromkeys([payload["prompts"][0]["prompt"], payload["prompts"][0].get("negative_prompt", ""), ""]))
    if manifest.get("engine") == "amecore":
        arch = manifest.get("arch")
        encoder = _AMECORE_ENCODERS.get(arch)
        if encoder is None:
            raise ValueError(f"Unsupported ameCORE architecture for preview encoding: {arch!r}")
        outputs = encoder(manifest["args"], texts, torch.device("cpu"))
    else:
        from run_control_sample_prompt import ENCODERS

        outputs = ENCODERS[manifest["script"]](manifest["args"], texts, torch.device("cpu"), None)
    commands = root / "commands"
    data = Path("te_outputs") / (name + ".safetensors")
    (commands / data.parent).mkdir(parents=True, exist_ok=True)
    sampling.save_prompt_te_outputs(str(commands / data), outputs)
    payload["te_outputs"] = data.as_posix()
    tmp = commands / (name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, commands / name)


if __name__ == "__main__":
    main()
