"""Exercise the startup dispatcher without leaking patches into the test process."""
import os
from pathlib import Path
import subprocess
import sys
import unittest


class ImportHookTests(unittest.TestCase):
    def test_hooks_share_one_wrapper_and_retire_after_the_last_target(self):
        root = Path(__file__).resolve().parents[2]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(root / "tools/python_startup"), str(root))),
                   ANIMA_TRAIN_ARCH="anima", ANIMA_TRAIN_METRICS="1", LORA_SCRIPTS_TRUE_LR_LOGGING="1",
                   ANIMA_TENSORBOARD_DIR="log", ANIMA_SAMPLE_METADATA="1", ANIMA_PREVIEW_LORAS_CONFIG="preview")
        script = """
import builtins, sys
from types import SimpleNamespace as NS
from unittest.mock import patch
from tools.python_startup import training_metrics, lr_logging
from backend.training.preview import metadata
original = builtins.__import__.__wrapped__
assert not hasattr(original, "_anima_register") and "torch" not in sys.modules
class Tracker:
    def start(self): return self.run_name
    def __init__(self, name, dest): self.dest = dest
sys.modules["accelerate.tracking"] = NS(TensorBoardTracker=Tracker)
sys.modules["library.optimizer"] = NS(get_scheduler_fix=lambda *args: None)
network = sys.modules["train_network"] = NS()
__import__("json")
tracker = Tracker("run", "old")
assert tracker.start() == "" and tracker.run_name == "run" and tracker.dest == "log"
assert getattr(sys.modules["library.optimizer"], lr_logging._OPTIMIZER_PATCH_FLAG)
network.NetworkTrainer = type("Trainer", (), {"train": lambda: None, "generate_step_logs": lambda: {}})
def sample(): pass
def wrapped(): pass
wrapped._anima_preview_loras = True
with patch("backend.training.preview.config.read_config", return_value={"architecture": "anima"}), \\
     patch.dict(sys.modules, {"backend.training.preview.sampling": NS(wrap_sampler=lambda f, doc: wrapped)}), \\
     patch.object(metadata, "_wrap_batch", side_effect=lambda f, arch: (__import__("json"), f)[1]) as batch, \\
     patch.object(metadata, "_wrap_image"), patch.object(metadata, "_wrap_kernel"), patch.object(metadata, "_patch_save_and_loader"):
    module = sys.modules["library.anima_train_utils"] = NS(__spec__=NS(_initializing=True), sample_images=sample,
        _sample_image_inference=sample, do_sample=sample, Image=NS(Image=NS(save=sample)), sampling=NS(get_sample_prompts=sample))
    __import__("json")
    assert module.sample_images is sample
    module.__spec__._initializing = False
    __import__("json")
    batch.assert_called_once_with(wrapped, "anima")
    assert builtins.__import__ is original
    assert getattr(network.NetworkTrainer, training_metrics._FLAG)
    assert getattr(network.NetworkTrainer, lr_logging._NETWORK_PATCH_FLAG)
"""
        result = subprocess.run([sys.executable, "-B", "-c", script], env=env, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))
