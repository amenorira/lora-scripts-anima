"""Automagic configuration contracts and fast Automagic5 runtime regressions."""
import copy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from backend.training.config.adapter import adapt_config
from backend.training.config.config_import import import_native_training_form
from backend.training.config.musubi_krea2 import (
    _build_krea2_optimizer_args,
    build_krea2_train_config,
    validate_krea2_config,
)
from backend.training.config.optimizer_contracts import (
    AUTOMAGIC4_OPTIMIZER_TYPE,
    AUTOMAGIC5_BETA1_DEFAULT,
    AUTOMAGIC5_DIR_DECAY_DEFAULT,
    AUTOMAGIC5_LR_RATE_DEFAULT,
    AUTOMAGIC5_MOVE_DECAY_DEFAULT,
    AUTOMAGIC5_OPTIMIZER_TYPE,
    AUTOMAGIC5_SNR_DECAY_DEFAULT,
    AUTOMAGIC_BETA2_DEFAULT,
    AUTOMAGIC_MAX_LR_DEFAULT,
    AUTOMAGIC_OPTIMIZER_TYPE,
    parse_optimizer_args,
)
from backend.training.config.training_config import (
    build_training_config,
    dump_training_config,
    extract_training_form,
    parse_training_config_text,
)
from backend.training.config.validation import validate_training_config
from tests.helpers import valid_training_config
from tests.training.test_multi_core_krea2 import krea2_config


OPTIMIZERS = (AUTOMAGIC_OPTIMIZER_TYPE, AUTOMAGIC4_OPTIMIZER_TYPE, AUTOMAGIC5_OPTIMIZER_TYPE)


class AutomagicConfigTests(unittest.TestCase):
    def test_fused_requires_single_gpu_no_accumulation_no_clipping_and_no_scaler(self):
        for optimizer in OPTIMIZERS:
            base = valid_training_config(
                optimizer_type=optimizer,
                automagic_fused=True,
                gradient_accumulation_steps=1,
                max_grad_norm=0,
                mixed_precision='bf16',
            )
            self.assertEqual(validate_training_config(base.copy(), gpu_ids=[0]), [])
            args = parse_optimizer_args(adapt_config(base, gpu_ids=[0])[0])[0]
            self.assertIs(args['fused'], True)
            self.assertIs(args['fused_guard'], True)
            for changes, gpu_ids, expected in (
                ({'gradient_accumulation_steps': 2}, [0], 'gradient_accumulation_steps'),
                ({'max_grad_norm': 1}, [0], 'max_grad_norm'),
                ({'mixed_precision': 'fp16'}, [0], 'mixed_precision'),
                ({}, [0, 1], 'one GPU'),
            ):
                with self.subTest(optimizer=optimizer, changes=changes, gpu_ids=gpu_ids):
                    form = {**base, **changes}
                    errors = validate_training_config(form.copy(), gpu_ids=gpu_ids)
                    self.assertTrue(any(expected in error for error in errors), errors)
                    native, _ = adapt_config(form, gpu_ids=gpu_ids)
                    args = parse_optimizer_args(native)[0]
                    self.assertIs(args['fused'], False)
                    self.assertNotIn('fused_guard', args)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            krea_base = krea2_config(root)
            krea_base.update(
                optimizer_type=AUTOMAGIC5_OPTIMIZER_TYPE,
                learning_rate='1e-4',
                automagic_fused=True,
                gradient_accumulation_steps=1,
                max_grad_norm=0,
                mixed_precision='bf16',
            )
            self.assertEqual(validate_krea2_config({**krea_base, 'gpu_ids': [0]}), [])
            # Top-level validate_training_config must also forward explicit gpu_ids to Krea 2.
            mgpu_errors = validate_training_config(dict(krea_base), gpu_ids=[0, 1])
            self.assertTrue(any('one GPU' in error for error in mgpu_errors), mgpu_errors)
            for changes, gpu_ids, expected in (
                ({'gradient_accumulation_steps': 2}, [0], 'gradient_accumulation_steps'),
                ({'max_grad_norm': 1}, [0], 'max_grad_norm'),
                ({'mixed_precision': 'fp16'}, [0], 'mixed_precision'),
                ({}, [0, 1], 'one GPU'),
            ):
                with self.subTest(profile='krea2-lora', changes=changes, gpu_ids=gpu_ids):
                    errors = validate_krea2_config({**krea_base, **changes, 'gpu_ids': gpu_ids})
                    self.assertTrue(any(expected in error for error in errors), errors)

            # Direct build_krea2_train_config strips injected fused_guard=True.
            built = build_krea2_train_config(
                {**krea_base, 'automagic_fused': False, 'optimizer_args_custom': 'fused_guard=True'},
                root / 'dataset.toml', root, root / 'log',
            )
            self.assertNotIn('fused_guard', parse_optimizer_args(built)[0])

        # Krea2Trainer.get_optimizer parses spaced optimizer_args and strips spaced fused_guard.
        musubi_src = str(Path(__file__).resolve().parents[2] / 'vendor/musubi-tuner/src')
        with patch.object(sys, 'path', [musubi_src, *sys.path]):
            from backend.training.execution import krea2_train

            captured = {}

            def _fake_super_get_optimizer(_self, args, trainable_params):
                captured['args'] = list(args.optimizer_args)
                return ('opt', 'name', None, lambda: None, lambda: None)

            trainer = krea2_train.Krea2Trainer()
            trainer._optimizer_processes = 1
            fake_args = SimpleNamespace(
                optimizer_type=AUTOMAGIC5_OPTIMIZER_TYPE,
                optimizer_args=[' fused = True ', ' fused_guard = False ', ' beta2 = 0.98 '],
                gradient_accumulation_steps=1,
                max_grad_norm=0,
                mixed_precision='bf16',
            )
            with patch.object(krea2_train.Krea2NetworkTrainer, 'get_optimizer', _fake_super_get_optimizer):
                trainer.get_optimizer(fake_args, [])
            self.assertEqual(
                captured['args'],
                [' fused = True ', ' beta2 = 0.98 ', 'fused_guard=True'],
            )

    def test_beta2_defaults_to_short_run_value_and_respects_custom_override(self):
        for optimizer in OPTIMIZERS:
            with self.subTest(optimizer=optimizer):
                base = valid_training_config(optimizer_type=optimizer)
                args = parse_optimizer_args(adapt_config(base)[0])[0]
                self.assertEqual(args['beta2'], AUTOMAGIC_BETA2_DEFAULT)

                override = valid_training_config(
                    optimizer_type=optimizer,
                    automagic_beta2=AUTOMAGIC_BETA2_DEFAULT,
                    optimizer_args_custom='beta2=0.999',
                )
                self.assertEqual(validate_training_config(override.copy()), [])
                args = parse_optimizer_args(adapt_config(override)[0])[0]
                self.assertEqual(args['beta2'], 0.999)

                krea_args = parse_optimizer_args({
                    'optimizer_args': _build_krea2_optimizer_args({'optimizer_type': optimizer}),
                })[0]
                self.assertEqual(krea_args['beta2'], AUTOMAGIC_BETA2_DEFAULT)

    def test_v5_defaults_overrides_constraints_and_legacy_rejection(self):
        expected_defaults = {
            'beta1': AUTOMAGIC5_BETA1_DEFAULT,
            'beta2': AUTOMAGIC_BETA2_DEFAULT,
            'snr_decay': AUTOMAGIC5_SNR_DECAY_DEFAULT,
            'lr_rate': AUTOMAGIC5_LR_RATE_DEFAULT,
            'dir_decay': AUTOMAGIC5_DIR_DECAY_DEFAULT,
            'auto_pools': False,
            'use_triton': False,
            'max_lr': AUTOMAGIC_MAX_LR_DEFAULT,
        }
        base = valid_training_config(optimizer_type=AUTOMAGIC5_OPTIMIZER_TYPE)
        self.assertEqual(validate_training_config(base.copy()), [])
        sd_args = parse_optimizer_args(adapt_config(base)[0])[0]
        for key, value in expected_defaults.items():
            self.assertEqual(sd_args[key], value, key)
        self.assertNotIn('move_decay', sd_args)

        krea_args = parse_optimizer_args({
            'optimizer_args': _build_krea2_optimizer_args({'optimizer_type': AUTOMAGIC5_OPTIMIZER_TYPE}),
        })[0]
        for key, value in expected_defaults.items():
            self.assertEqual(krea_args[key], value, key)
        self.assertNotIn('move_decay', krea_args)

        # Inactive automagic_move_decay (when beta1 != 0) must not leak, block validation, or override custom args.
        with tempfile.TemporaryDirectory() as directory:
            krea_hidden = {
                **krea2_config(Path(directory)),
                'optimizer_type': AUTOMAGIC5_OPTIMIZER_TYPE,
                'learning_rate': '1e-4',
                'automagic_beta1': 0.9,
            }
            for hidden_val in (0.95, -1, float('nan')):
                with self.subTest(hidden_move_decay=hidden_val):
                    sd_hidden = valid_training_config(
                        optimizer_type=AUTOMAGIC5_OPTIMIZER_TYPE,
                        automagic_beta1=0.9,
                        automagic_move_decay=hidden_val,
                    )
                    self.assertEqual(validate_training_config(sd_hidden.copy()), [])
                    self.assertNotIn('move_decay', parse_optimizer_args(adapt_config(sd_hidden)[0])[0])

                    krea_case = {**krea_hidden, 'automagic_move_decay': hidden_val}
                    self.assertEqual(validate_krea2_config(dict(krea_case)), [])
                    self.assertNotIn(
                        'move_decay',
                        parse_optimizer_args({'optimizer_args': _build_krea2_optimizer_args(krea_case)})[0],
                    )

            sd_custom_md = valid_training_config(
                optimizer_type=AUTOMAGIC5_OPTIMIZER_TYPE,
                automagic_beta1=0.9,
                automagic_move_decay=0.95,
                optimizer_args_custom='move_decay=0.8',
            )
            self.assertEqual(validate_training_config(sd_custom_md.copy()), [])
            self.assertEqual(parse_optimizer_args(adapt_config(sd_custom_md)[0])[0]['move_decay'], 0.8)

            krea_custom_md = {
                **krea_hidden,
                'automagic_move_decay': 0.95,
                'optimizer_args_custom': 'move_decay=0.8',
            }
            self.assertEqual(validate_krea2_config(dict(krea_custom_md)), [])
            self.assertEqual(
                parse_optimizer_args({'optimizer_args': _build_krea2_optimizer_args(krea_custom_md)})[0]['move_decay'],
                0.8,
            )

        custom_lines = (
            'beta1=0.0\nmove_decay=0.95\nsnr_decay=0.8\n'
            'lr_rate=0.05\ndir_decay=0.85\nauto_pools=True\nuse_triton=True'
        )
        expected_overrides = {
            'beta1': 0.0,
            'move_decay': 0.95,
            'snr_decay': 0.8,
            'lr_rate': 0.05,
            'dir_decay': 0.85,
            'auto_pools': True,
            'use_triton': True,
        }
        override_form = valid_training_config(
            optimizer_type=AUTOMAGIC5_OPTIMIZER_TYPE,
            optimizer_args_custom=custom_lines,
        )
        self.assertEqual(validate_training_config(override_form.copy()), [])
        sd_overridden = parse_optimizer_args(adapt_config(override_form)[0])[0]
        krea_overridden = parse_optimizer_args({
            'optimizer_args': _build_krea2_optimizer_args({
                'optimizer_type': AUTOMAGIC5_OPTIMIZER_TYPE,
                'optimizer_args_custom': custom_lines,
            }),
        })[0]
        for key, value in expected_overrides.items():
            self.assertEqual(sd_overridden[key], value, key)
            self.assertEqual(krea_overridden[key], value, key)

        # Scheduler lock, full_bf16/full_fp16 stripping, manual fused_guard stripping.
        constrained = valid_training_config(
            optimizer_type=AUTOMAGIC5_OPTIMIZER_TYPE,
            lr_scheduler='cosine',
            lr_warmup_steps=20,
            full_bf16=True,
            full_fp16=True,
            optimizer_args_custom='fused_guard=True',
        )
        adapted, warnings = adapt_config(constrained)
        self.assertEqual(adapted['lr_scheduler'], 'constant')
        self.assertEqual(adapted['lr_warmup_steps'], 0)
        self.assertNotIn('full_bf16', adapted)
        self.assertNotIn('full_fp16', adapted)
        adapted_args = parse_optimizer_args(adapted)[0]
        self.assertNotIn('fused_guard', adapted_args)
        self.assertTrue(any('fused_guard' in msg for msg in warnings), warnings)
        self.assertTrue(any('full_bf16' in msg for msg in warnings), warnings)
        self.assertTrue(any('full_fp16' in msg for msg in warnings), warnings)

        with tempfile.TemporaryDirectory() as directory:
            krea_base = krea2_config(Path(directory))
            krea_base.update(optimizer_type=AUTOMAGIC5_OPTIMIZER_TYPE, learning_rate='1e-4')

            # Reject legacy v3/v4 args, manual fused_guard, NaN, out-of-range v5 args, and LoRA+.
            invalid_cases = (
                ({'optimizer_args_custom': 'polarity_history=8'}, 'unsupported argument'),
                ({'optimizer_args_custom': 'clip_threshold=1.0'}, 'unsupported argument'),
                ({'optimizer_args_custom': 'sensitivity_quantile=0.9'}, 'unsupported argument'),
                ({'optimizer_args_custom': 'step_target=0.1'}, 'unsupported argument'),
                ({'optimizer_args_custom': 'fused_guard=True'}, 'unsupported argument'),
                ({'automagic_beta1': 1.0}, 'beta1'),
                ({'automagic_beta1': float('nan')}, 'automagic_beta1'),
                ({'automagic_beta2': float('nan')}, 'automagic_beta2'),
                ({'automagic_lr_rate': 0}, 'lr_rate'),
                ({'optimizer_args_custom': 'kahan_bits=2'}, 'kahan_bits'),
                ({'optimizer_args_custom': 'kahan_bits=True'}, 'kahan_bits'),
                ({'enable_loraplus': True, 'loraplus_lr_ratio': 4}, 'enable_loraplus'),
            )
            for updates, expected in invalid_cases:
                with self.subTest(updates=updates):
                    sd_errors = validate_training_config(
                        valid_training_config(optimizer_type=AUTOMAGIC5_OPTIMIZER_TYPE, **updates)
                    )
                    self.assertTrue(any(expected in error for error in sd_errors), sd_errors)
                    krea_errors = validate_krea2_config({**krea_base, **updates})
                    self.assertTrue(any(expected in error for error in krea_errors), krea_errors)

    def test_v5_toml_and_yaml_round_trip_across_profiles_without_leaking_fused_guard(self):
        v5_values = {
            'optimizer_type': AUTOMAGIC5_OPTIMIZER_TYPE,
            'learning_rate': 2e-4,
            'automagic_min_lr': 1e-7,
            'automagic_max_lr': 0.05,
            'automagic_beta1': 0.0,
            'automagic_beta2': 0.98,
            'automagic_move_decay': 0.95,
            'automagic_snr_decay': 0.8,
            'automagic_lr_rate': 0.05,
            'automagic_dir_decay': 0.85,
            'automagic_auto_pools': True,
            'automagic_fused': True,
            'automagic_use_triton': True,
            'optimizer_args_custom': 'kahan_bits=16',
            'gradient_accumulation_steps': 1,
            'max_grad_norm': 0,
            'mixed_precision': 'bf16',
        }
        sd_form = valid_training_config(**v5_values, eps=1e-20, weight_decay=0.01)
        self.assertEqual(validate_training_config(sd_form.copy(), gpu_ids=[0]), [])
        native_sd, _ = adapt_config(sd_form, gpu_ids=[0])
        self.assertIn('fused_guard=True', native_sd['optimizer_args'])

        imported_sd = import_native_training_form(native_sd)
        self.assertNotIn('fused_guard', imported_sd.get('optimizer_args_custom', ''))
        self.assertEqual(imported_sd['optimizer_args_custom'], 'kahan_bits=16')
        for key in ('automagic_beta1', 'automagic_move_decay', 'automagic_snr_decay',
                    'automagic_lr_rate', 'automagic_dir_decay', 'automagic_auto_pools',
                    'automagic_fused', 'automagic_use_triton'):
            self.assertEqual(imported_sd[key], v5_values[key], key)
        self.assertEqual(adapt_config(imported_sd, gpu_ids=[0])[0]['optimizer_args'], native_sd['optimizer_args'])

        sd_yaml = extract_training_form(parse_training_config_text(dump_training_config(
            build_training_config(sd_form, profile_id='anima-lora')
        )))
        self.assertEqual(adapt_config(sd_yaml, gpu_ids=[0])[0]['optimizer_args'], native_sd['optimizer_args'])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            krea_form = {
                **krea2_config(root),
                **v5_values,
                'krea_optimizer_eps': 1e-20,
                'krea_optimizer_weight_decay': 0.01,
            }
            self.assertEqual(validate_krea2_config({**krea_form, 'gpu_ids': [0]}), [])
            native_krea = build_krea2_train_config(krea_form, root / 'dataset.toml', root, root / 'log')
            self.assertNotIn('fused_guard=True', native_krea['optimizer_args'])
            imported_krea = import_native_training_form(native_krea, profile_id='krea2-lora')
            self.assertEqual(imported_krea['optimizer_args_custom'], 'kahan_bits=16')
            for key in ('automagic_beta1', 'automagic_move_decay', 'automagic_snr_decay',
                        'automagic_lr_rate', 'automagic_dir_decay', 'automagic_auto_pools',
                        'automagic_fused', 'automagic_use_triton'):
                self.assertEqual(imported_krea[key], v5_values[key], key)
            self.assertEqual(
                _build_krea2_optimizer_args(imported_krea),
                native_krea['optimizer_args'],
            )
            krea_yaml = extract_training_form(parse_training_config_text(dump_training_config(
                build_training_config(krea_form, profile_id='krea2-lora')
            )))
            self.assertEqual(
                build_krea2_train_config(krea_yaml, root / 'dataset.toml', root, root / 'log')['optimizer_args'],
                native_krea['optimizer_args'],
            )

    def test_resolve_automagic_triton_and_preflight_soft_downgrade(self):
        from backend.training.core_registry import get_profile
        from backend.training.execution import krea2_preflight, sd_scripts_preflight, supervisor
        from backend.training.execution.preparation import resolve_automagic_triton

        rocm_caps = {'backend': 'rocm', 'capabilities': {'triton': {'supported': True, 'installed': True}}}
        cpu_caps = {'backend': 'cpu', 'capabilities': {'triton': {'supported': False, 'installed': False}}}
        cuda_no_triton = {'backend': 'cuda', 'capabilities': {'triton': {'supported': True, 'installed': False}}}
        cuda_ok = {'backend': 'cuda', 'capabilities': {'triton': {'supported': True, 'installed': True}}}

        raw_args = ['beta2=0.99', 'use_triton=True', 'fused=False']
        for caps, keyword in ((rocm_caps, 'ROCm'), (cpu_caps, 'CUDA'), (cuda_no_triton, 'Triton')):
            with self.subTest(backend=caps['backend']):
                updated, warning = resolve_automagic_triton(AUTOMAGIC5_OPTIMIZER_TYPE, raw_args, caps)
                self.assertIn(keyword, warning)
                self.assertEqual(parse_optimizer_args({'optimizer_args': updated})[0]['use_triton'], False)

        unchanged, no_warn = resolve_automagic_triton(AUTOMAGIC5_OPTIMIZER_TYPE, raw_args, cuda_ok)
        self.assertEqual(no_warn, '')
        self.assertEqual(unchanged, raw_args)

        def _run_inline(coro):
            try:
                coro.send(None)
            except StopIteration as stop:
                return stop.value
            finally:
                coro.close()
            raise AssertionError('Unexpected suspension')

        async def _inline_to_thread(func, /, *args, **kwargs):
            return func(*args, **kwargs)

        # sd-scripts preflight rewrites use_triton=False with warning instead of blocking launch.
        for caps in (rocm_caps, cuda_no_triton):
            with self.subTest(sd_preflight=caps['backend']):
                cfg = valid_training_config(
                    'anima-lora',
                    optimizer_type=AUTOMAGIC5_OPTIMIZER_TYPE,
                    automagic_use_triton=True,
                )
                with patch.object(sd_scripts_preflight, 'get_accelerator_capabilities', return_value=caps), \
                     patch.object(sd_scripts_preflight, '_settled_to_thread', side_effect=_inline_to_thread), \
                     patch.object(supervisor, 'is_rocm_backend', return_value=caps['backend'] == 'rocm'), \
                     patch.object(sd_scripts_preflight, '_registered_dataset_subsets',
                                  return_value=[{'is_reg': False, 'image_count': 4, 'image_paths': []}]), \
                     patch.object(sd_scripts_preflight, 'estimate_training_steps',
                                  return_value={'total_steps': 100, 'gpu_processes': 1}):
                    settings, err = _run_inline(
                        sd_scripts_preflight.prepare_settings(cfg, [0], get_profile('anima-lora'))
                    )
                self.assertIsNone(err)
                self.assertIs(parse_optimizer_args(settings.config)[0]['use_triton'], False)
                self.assertTrue(any('PyTorch' in w for w in settings.warnings), settings.warnings)

        # Krea 2 preflight stays ok=True and surfaces Triton fallback warning.
        with tempfile.TemporaryDirectory() as directory:
            krea_cfg = {
                **krea2_config(Path(directory)),
                'optimizer_type': AUTOMAGIC5_OPTIMIZER_TYPE,
                'learning_rate': '1e-4',
                'automagic_use_triton': True,
                'gpu_ids': [0],
            }
            fake_cache = {'image_count': 2, 'ready': True, 'conflicts': []}
            for caps in (rocm_caps, cuda_no_triton):
                with self.subTest(krea_preflight=caps['backend']), \
                     patch.object(krea2_preflight, 'shared_runtime_status', return_value={'ok': True, 'errors': []}), \
                     patch.object(krea2_preflight, 'get_accelerator_capabilities', return_value=caps), \
                     patch.object(krea2_preflight, 'dataset_groups', return_value=[]), \
                     patch.object(krea2_preflight, 'get_krea2_cache_status', return_value=fake_cache):
                    result = krea2_preflight.krea2_preflight(krea_cfg, require_cache=True)
                self.assertTrue(result['ok'], result['errors'])
                self.assertTrue(any('PyTorch' in w for w in result['warnings']), result['warnings'])


class Automagic5RuntimeTests(unittest.TestCase):
    def test_constructor_validation_and_rocm_triton_guard(self):
        import torch
        from vendor.automagic_optimizer.integration import Automagic5

        p = torch.nn.Parameter(torch.ones(2, 2))
        for kwargs, expected in (
            ({'lr': True}, 'lr'),
            ({'lr': float('nan')}, 'lr'),
            ({'min_lr': 1e-2, 'lr': 1e-4, 'max_lr': 1e-1}, 'min_lr <= lr <= max_lr'),
            ({'beta1': -0.1}, 'beta1'),
            ({'beta1': 1.0}, 'beta1'),
            ({'beta1': True}, 'beta1'),
            ({'beta2': 1.0}, 'beta2'),
            ({'move_decay': 1.0}, 'move_decay'),
            ({'snr_decay': float('inf')}, 'snr_decay'),
            ({'lr_rate': 0.0}, 'lr_rate'),
            ({'dir_decay': -0.1}, 'dir_decay'),
            ({'kahan': 1}, 'kahan'),
            ({'kahan_bits': 2}, 'kahan_bits'),
            ({'kahan_bits': 8.0}, 'kahan_bits'),
            ({'kahan_bits': True}, 'kahan_bits'),
            ({'auto_pools': 0}, 'auto_pools'),
            ({'use_triton': 'true'}, 'use_triton'),
            ({'fused': True}, 'fused_guard'),
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, expected):
                    Automagic5([p], **kwargs)

        with self.assertRaisesRegex(ValueError, 'parameter-group lr'):
            Automagic5([{'params': [p], 'lr': 1.0}], lr=1e-4, max_lr=1e-3)

        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                low = torch.nn.Parameter(torch.ones(2, 2, dtype=dtype))
                with self.assertRaisesRegex(ValueError, 'FP32'):
                    Automagic5([low])

        for removed in ('polarity_history', 'clip_threshold', 'sensitivity_quantile', 'step_target'):
            with self.subTest(removed=removed):
                with self.assertRaises(TypeError):
                    Automagic5([p], **{removed: 1})

        from vendor.automagic_optimizer import automagic5 as _am5_mod

        with patch.object(torch.version, 'hip', '7.2.0'), \
             self.assertLogs('vendor.automagic_optimizer.integration', level='WARNING') as rocm_hip_logs:
            opt = Automagic5([p], use_triton=True)
        self.assertFalse(opt.use_triton)
        self.assertTrue(any('ROCm' in msg for msg in rocm_hip_logs.output), rocm_hip_logs.output)

        with patch.object(torch.version, 'hip', None), \
             patch.object(torch, '__version__', '2.9.1+rocm7.2'), \
             self.assertLogs('vendor.automagic_optimizer.integration', level='WARNING') as rocm_ver_logs:
            opt_rocm = Automagic5([p], use_triton=True)
        self.assertFalse(opt_rocm.use_triton)
        self.assertTrue(any('ROCm' in msg for msg in rocm_ver_logs.output), rocm_ver_logs.output)

        with patch.object(torch.version, 'hip', None), \
             patch.object(_am5_mod, '_HAS_TRITON', False), \
             self.assertLogs('vendor.automagic_optimizer.integration', level='WARNING') as no_triton_logs:
            opt_no_triton = Automagic5([p], use_triton=True)
        self.assertFalse(opt_no_triton.use_triton)
        self.assertTrue(any('Triton is not available' in msg for msg in no_triton_logs.output), no_triton_logs.output)

    def test_shapes_momentum_modes_fused_and_grad_sanitization(self):
        import torch
        from vendor.automagic_optimizer.integration import Automagic5

        for beta1, fused in ((0.9, False), (0.0, False), (0.9, True), (0.0, True)):
            with self.subTest(beta1=beta1, fused=fused):
                torch.manual_seed(11)
                params = [
                    torch.nn.Parameter(torch.tensor(1.5)),
                    torch.nn.Parameter(torch.randn(4)),
                    torch.nn.Parameter(torch.randn(4, 4)),
                    torch.nn.Parameter(torch.randn(2, 2, 2, 2)),
                ]
                initial = [p.detach().clone() for p in params]
                opt = Automagic5(
                    params, lr=1e-3, max_lr=0.1, beta1=beta1,
                    fused=fused, fused_guard=fused, use_triton=False,
                )
                self.assertIs(opt.use_momentum, beta1 > 0.0)
                for _ in range(2):
                    loss = sum(p.square().sum() for p in params)
                    loss.backward()
                    opt.step()
                for p, before in zip(params, initial):
                    self.assertIsNone(p.grad)
                    self.assertTrue(torch.isfinite(p).all())
                    self.assertFalse(torch.equal(p, before))
                    self.assertEqual(opt.state[p]['recent_move'].dtype, torch.int8)

        # NaN/Inf gradients are sanitized; sparse gradients raise RuntimeError.
        p = torch.nn.Parameter(torch.tensor([[1.0, -2.0], [0.5, 3.0]]))
        opt = Automagic5([p], lr=1e-3, max_lr=0.1, use_triton=False)
        p.grad = torch.tensor([[float('nan'), float('inf')], [float('-inf'), 1.0]])
        opt.step()
        self.assertTrue(torch.isfinite(p).all())

        sparse_p = torch.nn.Parameter(torch.ones(2, 2))
        sparse_opt = Automagic5([sparse_p], use_triton=False)
        sparse_p.grad = torch.sparse_coo_tensor(torch.tensor([[0], [0]]), torch.tensor([1.0]), (2, 2))
        with self.assertRaisesRegex(RuntimeError, 'sparse'):
            sparse_opt.step()

    def test_cosine_snr_lr_direction_and_lr_logging_integration(self):
        import torch
        from tools.python_startup.lr_logging import (
            EffectiveLrNoOpScheduler,
            optimizer_owns_schedule,
            read_learning_rates,
        )
        from vendor.automagic_optimizer.integration import Automagic5

        def run_direction(sign_pattern):
            torch.manual_seed(7)
            p = torch.nn.Parameter(torch.ones(4, 4))
            opt = Automagic5([p], lr=1e-3, min_lr=1e-5, max_lr=1e-1, lr_rate=0.2, use_triton=False)
            for sign in sign_pattern:
                p.grad = torch.full_like(p, float(sign))
                opt.step()
            return opt

        up_opt = run_direction([1, 1, 1, 1, 1, 1])
        down_opt = run_direction([1, -1, 1, -1, 1, -1])
        up_lr = up_opt.get_learning_rates()[0]
        down_lr = down_opt.get_learning_rates()[0]
        self.assertGreater(up_lr, 1e-3)
        self.assertLessEqual(up_lr, 1e-1)
        self.assertLess(down_lr, 1e-3)
        self.assertGreaterEqual(down_lr, 1e-5)

        self.assertTrue(optimizer_owns_schedule(up_opt))
        self.assertEqual(read_learning_rates(up_opt), up_opt.get_learning_rates())
        self.assertEqual(EffectiveLrNoOpScheduler(up_opt).get_last_lr(), up_opt.get_learning_rates())

    def test_checkpoint_state_dict_resume_matches_across_normal_and_fused(self):
        import torch
        from vendor.automagic_optimizer.integration import Automagic5

        for fused, auto_pools in ((False, False), (True, False), (False, True)):
            with self.subTest(fused=fused, auto_pools=auto_pools):
                torch.manual_seed(42)
                params = [
                    torch.nn.Parameter(torch.randn(4)),
                    torch.nn.Parameter(torch.randn(4, 4)),
                    torch.nn.Parameter(torch.randn(8, 4)),
                ]
                kwargs = dict(
                    lr=1e-3, max_lr=0.1, fused=fused, fused_guard=fused,
                    auto_pools=auto_pools, use_triton=False,
                )
                opt = Automagic5(params, **kwargs)
                if auto_pools:
                    self.assertGreater(len(opt._pools), 1)
                for _ in range(4):
                    sum(p.square().sum() for p in params).backward()
                    opt.step()

                checkpoint = copy.deepcopy(opt.state_dict())
                for entry in checkpoint['state'].values():
                    self.assertNotIn('kahan_rem', entry)
                restored_params = [torch.nn.Parameter(p.detach().clone()) for p in params]
                restored = Automagic5(restored_params, **kwargs)
                restored.load_state_dict(checkpoint)

                torch.testing.assert_close(
                    torch.tensor(restored.get_learning_rates()),
                    torch.tensor(opt.get_learning_rates()),
                    rtol=1e-6, atol=0,
                )
                for p, rp in zip(params, restored_params):
                    self.assertEqual(restored.state[rp]['step'], opt.state[p]['step'])
                    self.assertEqual(restored.state[rp]['recent_move'].dtype, torch.int8)
                    self.assertEqual(restored.state[rp]['move_scale'].dtype, torch.float32)

                for cur_params, cur_opt in ((params, opt), (restored_params, restored)):
                    torch.manual_seed(999)
                    sum(p.square().sum() for p in cur_params).backward()
                    cur_opt.step()
                for p, rp in zip(params, restored_params):
                    torch.testing.assert_close(rp, p)
                    self.assertEqual(restored.state[rp]['step'], opt.state[p]['step'])

    def test_pool_and_group_lr_stay_synced_across_dropped_delayed_and_cleared_params(self):
        import torch
        from vendor.automagic_optimizer.integration import Automagic3, Automagic4, Automagic5

        cases = (
            ('v3', lambda ps: Automagic3(ps, lr=1e-3, min_lr=1e-5, max_lr=0.1, polarity_history=2), 3, 5),
            ('v4', lambda ps: Automagic4(ps, lr=1e-3, min_lr=1e-5, max_lr=0.1, polarity_history=2), 3, 6),
            ('v5_flat', lambda ps: Automagic5(ps, lr=1e-3, min_lr=1e-5, max_lr=0.1, lr_rate=0.2, auto_pools=False, use_triton=False), 3, 6),
            ('v5_pools', lambda ps: Automagic5(ps, lr=1e-3, min_lr=1e-5, max_lr=0.1, lr_rate=0.2, auto_pools=True, use_triton=False), 12, 6),
        )
        for name, factory, count, warmup_steps in cases:
            with self.subTest(case=name):
                torch.manual_seed(17)
                params = [torch.nn.Parameter(torch.randn(4, 4)) for _ in range(count)]
                opt = factory(params)
                if name == 'v5_pools':
                    self.assertGreater(len(opt._pools), 1)
                    target_params = next(pp for _, pp, _, _ in opt._pools if len(pp) >= 3)
                else:
                    target_params = params
                p_kept, p_dropped, p_delayed = target_params[:3]

                for _ in range(warmup_steps):
                    for p in params:
                        p.grad = None if p is p_delayed else torch.ones_like(p)
                    opt.step()

                self.assertGreater(float(opt.state[p_kept]['lr']), 1.2e-3)
                opt.state.pop(p_dropped)
                for p in params:
                    p.grad = torch.ones_like(p)
                opt.step()

                kept_lr = opt.state[p_kept]['lr']
                self.assertGreater(float(kept_lr), 1.2e-3)
                torch.testing.assert_close(opt.state[p_dropped]['lr'], kept_lr, rtol=1e-6, atol=0)
                torch.testing.assert_close(opt.state[p_delayed]['lr'], kept_lr, rtol=1e-6, atol=0)

                before_clear = opt.get_learning_rates()
                opt.state.clear()
                self.assertEqual(opt.get_learning_rates(), before_clear)
                for p in params:
                    p.grad = torch.ones_like(p)
                opt.step()
                self.assertGreater(float(opt.state[p_kept]['lr']), 1.2e-3)
                for p in target_params:
                    torch.testing.assert_close(opt.state[p]['lr'], opt.state[p_kept]['lr'], rtol=1e-6, atol=0)

    def test_load_state_dict_clamps_and_caches_group_and_pool_lr(self):
        import torch
        from vendor.automagic_optimizer.integration import Automagic3, Automagic5

        cases = (
            (
                'v3',
                lambda ps, max_lr: Automagic3(ps, lr=1e-3, min_lr=1e-5, max_lr=max_lr, polarity_history=2),
                3,
            ),
            (
                'v5_flat',
                lambda ps, max_lr: Automagic5(
                    ps, lr=1e-3, min_lr=1e-5, max_lr=max_lr, lr_rate=0.05 if max_lr < 0.01 else 0.2,
                    auto_pools=False, use_triton=False,
                ),
                3,
            ),
            (
                'v5_pools',
                lambda ps, max_lr: Automagic5(
                    ps, lr=1e-3, min_lr=1e-5, max_lr=max_lr, lr_rate=0.05 if max_lr < 0.01 else 0.2,
                    auto_pools=True, use_triton=False,
                ),
                12,
            ),
        )
        for name, factory, count in cases:
            with self.subTest(case=name):
                torch.manual_seed(23)
                params = [torch.nn.Parameter(torch.randn(4, 4)) for _ in range(count)]
                opt = factory(params, 0.1)
                for _ in range(6):
                    for p in params:
                        p.grad = torch.ones_like(p)
                    opt.step()
                self.assertTrue(all(lr > 1.5e-3 for lr in opt.get_learning_rates()))

                checkpoint = copy.deepcopy(opt.state_dict())
                tight_max = 1.2e-3
                tight_max_f32 = float(torch.tensor(tight_max, dtype=torch.float32))
                restored_params = [torch.nn.Parameter(p.detach().clone()) for p in params]
                restored = factory(restored_params, tight_max)
                restored.load_state_dict(checkpoint)

                self.assertTrue(all(lr <= tight_max_f32 for lr in restored.get_learning_rates()))
                if name == 'v3':
                    self.assertIsNotNone(restored._group_lr_t[0])
                    self.assertLessEqual(float(restored._group_lr_t[0]), tight_max_f32)
                    target_params = restored_params
                else:
                    self.assertTrue(all(t is not None and float(t) <= tight_max_f32 for t in restored._pool_lr_t))
                    for p in restored_params:
                        self.assertLessEqual(float(restored.state[p]['lr']), tight_max_f32)
                    target_params = next(pp for _, pp, _, _ in restored._pools if len(pp) >= 2) if name == 'v5_pools' else restored_params

                dropped, kept = target_params[0], target_params[1]
                restored.state.pop(dropped)
                for p in restored_params:
                    p.grad = torch.ones_like(p)
                restored.step()
                self.assertGreater(float(restored.state[dropped]['lr']), 1.1e-3)
                self.assertLessEqual(float(restored.state[dropped]['lr']), tight_max_f32)
                torch.testing.assert_close(restored.state[dropped]['lr'], restored.state[kept]['lr'], rtol=1e-6, atol=0)


if __name__ == '__main__':
    unittest.main()
