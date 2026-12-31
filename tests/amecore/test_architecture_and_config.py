"""架构红线、轻量化导入、TrainConfig 与 CLI 解析测试。"""
from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AMECORE_DIR = PROJECT_ROOT / "amecore"
BRIDGE_DIR = AMECORE_DIR / "bridge"


def _collect_imports(py_file: Path) -> list[tuple[int, str]]:
    """通过 AST 提取文件内全部静态 import / from ... import 目标模块名。"""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.append((node.lineno, node.module))
    return found


class TestArchitectureBoundaries(unittest.TestCase):
    """验证三条架构红线与依赖隔离。"""

    def test_library_imports_confined_to_bridge_and_no_musubi(self) -> None:
        library_violations: list[str] = []
        musubi_violations: list[str] = []

        for py_file in sorted(AMECORE_DIR.rglob("*.py")):
            in_bridge = BRIDGE_DIR in py_file.parents
            for lineno, mod_name in _collect_imports(py_file):
                top = mod_name.split(".", 1)[0]
                if top == "musubi_tuner":
                    musubi_violations.append(f"{py_file.relative_to(PROJECT_ROOT)}:{lineno} -> {mod_name}")
                if top == "library" and not in_bridge:
                    library_violations.append(f"{py_file.relative_to(PROJECT_ROOT)}:{lineno} -> {mod_name}")

        self.assertEqual(musubi_violations, [], f"发现禁止的 musubi_tuner 导入: {musubi_violations}")
        self.assertEqual(library_violations, [], f"发现越界 library.* 导入（仅允许 amecore/bridge/）: {library_violations}")

    def test_lightweight_imports_do_not_eager_load_heavy_deps(self) -> None:
        version_file = AMECORE_DIR / "VERSION"
        self.assertTrue(version_file.is_file(), "缺少 amecore/VERSION 文件")
        expected_version = version_file.read_text(encoding="utf-8").strip()
        self.assertRegex(expected_version, r"^\d{2}\.\d{3,4}\.[0-9a-f]{5}$")

        script = (
            "import sys\n"
            "import amecore\n"
            f"assert amecore.__version__ == {expected_version!r}, f'版本号不一致: {{amecore.__version__!r}}'\n"
            "assert \"ame's Composable Optimized Runtime Engine\" in (amecore.__doc__ or ''), '包 docstring 缺少最新全称'\n"
            "assert 'torch' not in sys.modules, 'import amecore 不应提前导入 torch'\n"
            "import amecore.config\n"
            "import amecore.data.protocol\n"
            "import amecore.models.base\n"
            "import amecore.models.registry\n"
            "assert 'torch' not in sys.modules, 'amecore/config 不应提前导入 torch'\n"
            "assert not any(m == 'library' or m.startswith('library.') for m in sys.modules), '不应提前导入 library'\n"
            "plugin = amecore.models.registry.get_plugin('krea2')\n"
            "assert plugin.spec.arch == 'krea2'\n"
            "assert not any(m == 'library' or m.startswith('library.') for m in sys.modules), 'get_plugin(krea2) 不应触发 library 导入'\n"
            "import amecore.network\n"
            "assert 'transformers' not in sys.modules, '导入 amecore.network 不应提前拉起 transformers'\n"
            "assert 'diffusers' not in sys.modules, '导入 amecore.network 不应提前拉起 diffusers'\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"轻量导入校验失败:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )


class TestTrainConfigAndCli(unittest.TestCase):
    """验证 TrainConfig TOML/字典加载、联动规则、CLI 覆写与插件注册表。"""

    def test_config_from_toml_and_post_init_links(self) -> None:
        from amecore.config import TrainConfig

        toml_text = """
arch = "krea2"
pretrained_model_name_or_path = "dit.safetensors"
resolution = "1024,768"
fp8_scaled = true
krea_target_mode = "blocks"
min_timestep = 100
max_timestep = 800
preserve_distribution_shape = true
compile_seq_align = 256
cache_latents = false
cache_latents_to_disk = true
cache_text_encoder_outputs = false
cache_text_encoder_outputs_to_disk = true
gradient_checkpointing = false
unsloth_offload_checkpointing = true
network_args = ["algo=lokr", "factor=8", "bypass_mode=true"]
optimizer_args = ["weight_decay=0.01", "betas=(0.9, 0.99)"]

[subset_timestep_offsets]
style_a = 0.5
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.toml"
            path.write_text(toml_text, encoding="utf-8")
            cfg = TrainConfig.from_toml(path, overrides={"learning_rate": 2e-4})

        self.assertEqual(cfg.arch, "krea2")
        self.assertEqual(cfg.resolved_resolution(), (1024, 768))
        self.assertTrue(cfg.fp8_scaled)
        self.assertEqual(cfg.krea_target_mode, "blocks")
        self.assertEqual((cfg.min_timestep, cfg.max_timestep), (100, 800))
        self.assertTrue(cfg.preserve_distribution_shape)
        self.assertEqual(cfg.compile_seq_align, 256)
        # __post_init__ 联动
        self.assertTrue(cfg.cache_latents)
        self.assertTrue(cfg.cache_text_encoder_outputs)
        self.assertTrue(cfg.gradient_checkpointing)
        self.assertAlmostEqual(cfg.learning_rate, 2e-4)
        self.assertEqual(cfg.parsed_network_args(), {"algo": "lokr", "factor": 8, "bypass_mode": True})
        self.assertEqual(cfg.parsed_optimizer_args(), {"weight_decay": 0.01, "betas": (0.9, 0.99)})
        self.assertEqual(cfg.subset_timestep_offsets, {"style_a": 0.5})

        ns = cfg.to_namespace()
        self.assertEqual(ns.resolution, (1024, 768))

    def test_cli_parse_overrides(self) -> None:
        from amecore.cli import parse_config
        from amecore.config import TrainConfig

        cfg, log_level = parse_config(
            [
                "--arch", "krea2",
                "--log_level", "DEBUG",
                "--no_metadata",
                "--logit_mean", "-1.09",
                "--network_dim=16",
                "--network_args", "algo=loha",
                "--network_args", "rs_lora=true",
                "--optimizer_args", "betas=(0.9,0.99)",
            ]
        )
        self.assertEqual(cfg.arch, "krea2")
        self.assertEqual(log_level, 10)
        self.assertTrue(cfg.no_metadata)
        self.assertAlmostEqual(cfg.logit_mean, -1.09)
        self.assertEqual(cfg.network_dim, 16)
        self.assertEqual(cfg.parsed_network_args(), {"algo": "loha", "rs_lora": True})
        self.assertEqual(cfg.optimizer_args, ["betas=(0.9,0.99)"])
        self.assertEqual(cfg.parsed_optimizer_args(), {"betas": (0.9, 0.99)})

        # 单值 --key=val 与 from_dict 字符串输入均不得按逗号劈裂 tuple 参数；base_weights 保留逗号拆分
        cfg_eq, _ = parse_config(["--optimizer_args=betas=(0.9,0.95)", "--network_args=algo=lokr"])
        self.assertEqual(cfg_eq.optimizer_args, ["betas=(0.9,0.95)"])
        self.assertEqual(cfg_eq.parsed_optimizer_args(), {"betas": (0.9, 0.95)})
        self.assertEqual(cfg_eq.network_args, ["algo=lokr"])

        cfg_str = TrainConfig.from_dict({
            "optimizer_args": "betas=(0.9,0.999)",
            "network_args": "exclude_patterns=['a','b']",
            "base_weights": "lora1.safetensors, lora2.safetensors",
        })
        self.assertEqual(cfg_str.optimizer_args, ["betas=(0.9,0.999)"])
        self.assertEqual(cfg_str.parsed_optimizer_args(), {"betas": (0.9, 0.999)})
        self.assertEqual(cfg_str.network_args, ["exclude_patterns=['a','b']"])
        self.assertEqual(cfg_str.base_weights, ["lora1.safetensors", "lora2.safetensors"])

    def test_plugin_registry(self) -> None:
        from amecore.models.registry import get_plugin, list_plugins

        self.assertIn("krea2", list_plugins())
        plugin = get_plugin("krea2")
        self.assertEqual(plugin.spec.arch, "krea2")
        self.assertEqual(plugin.spec.reso_step, 16)
        self.assertEqual(plugin.spec.cache_suffixes, ("_krea2.npz", "_krea2_te.npz"))
        with self.assertRaises(KeyError):
            get_plugin("nonexistent_arch_xyz")

    def test_lora_krea2_alias_module_and_cli_script_entry(self) -> None:
        import importlib
        from amecore.config import TrainConfig
        from amecore.network.loader import is_native_lora_module

        self.assertEqual(TrainConfig().network_module, "amecore.lora_krea2")
        self.assertIsNone(TrainConfig().save_every_n_epochs)
        self.assertIsNone(TrainConfig.from_dict({"save_every_n_epochs": None}).save_every_n_epochs)
        self.assertTrue(is_native_lora_module("amecore.lora_krea2"))
        self.assertTrue(is_native_lora_module("amecore.lora"))
        self.assertTrue(is_native_lora_module("amecore.lora_future"))
        self.assertFalse(is_native_lora_module("amecore.network.lora"))
        self.assertFalse(is_native_lora_module("lycoris.kohya"))

        alias = importlib.import_module("amecore.lora_krea2")
        self.assertTrue(hasattr(alias, "LoRANetwork"))
        self.assertTrue(hasattr(alias, "LoRAModule"))
        self.assertTrue(callable(alias.create_network))

        # 直接以脚本方式运行 ./amecore/cli.py --help（验证 supervisor 直启入口）
        proc = subprocess.run(
            [sys.executable, str(AMECORE_DIR / "cli.py"), "--help"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--arch", proc.stdout)
        self.assertIn("--config_file", proc.stdout)

    def test_config_consistency_optional_none_and_toml_section_overrides(self) -> None:
        from amecore.config import TrainConfig

        # 1) __post_init__ 与 from_dict 在 cache_latents=False, cache_latents_to_disk=True 行为完全一致
        with self.assertLogs("amecore.config", level="WARNING"):
            direct_both = TrainConfig(cache_latents=False, cache_latents_to_disk=True)
        with self.assertLogs("amecore.config", level="WARNING"):
            dict_both = TrainConfig.from_dict({"cache_latents": False, "cache_latents_to_disk": True})
        self.assertEqual((direct_both.cache_latents, direct_both.cache_latents_to_disk), (True, True))
        self.assertEqual((dict_both.cache_latents, dict_both.cache_latents_to_disk), (True, True))

        # 仅关闭 cache_latents 时同步关闭 cache_latents_to_disk
        direct_off = TrainConfig(cache_latents=False)
        dict_off = TrainConfig.from_dict({"cache_latents": False})
        self.assertEqual((direct_off.cache_latents, direct_off.cache_latents_to_disk), (False, False))
        self.assertEqual((dict_off.cache_latents, dict_off.cache_latents_to_disk), (False, False))

        # 2) Optional 字段显式传 None 不应被静默忽略（含 compile_dynamic=None）
        cfg_none = TrainConfig.from_dict({"compile_dynamic": None, "caption_prefix": None})
        self.assertIsNone(cfg_none.compile_dynamic)
        self.assertIsNone(cfg_none.caption_prefix)

        # 3) from_toml 先展平分表再合 overrides，防止分表覆盖命令行覆写参数
        toml_text = """
learning_rate = 5e-5

[optimizer]
learning_rate = 1e-4
optimizer_type = "AdamW"
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sectioned.toml"
            path.write_text(toml_text, encoding="utf-8")
            cfg = TrainConfig.from_toml(path, overrides={"learning_rate": 3e-4, "optimizer_type": "SGD"})
        self.assertAlmostEqual(cfg.learning_rate, 3e-4)
        self.assertEqual(cfg.optimizer_type, "SGD")


if __name__ == "__main__":
    unittest.main()
