"""Compatibility shims for running official research model code in this artifact env."""

from __future__ import annotations

import os
import pickle
import sys
import types
import importlib.util


def _install_xformers_shim() -> None:
    import torch.nn.functional as F

    def memory_efficient_attention(q, k, v, p=0.0, attn_bias=None):
        del attn_bias
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=p)
        return out.permute(0, 2, 1, 3).contiguous()

    xformers = types.ModuleType("xformers")
    ops = types.ModuleType("xformers.ops")
    fmha = types.ModuleType("xformers.ops.fmha")
    ops.memory_efficient_attention = memory_efficient_attention

    class BlockDiagonalMask:
        @staticmethod
        def from_seqlens(*_args, **_kwargs):
            return None

    fmha.BlockDiagonalMask = BlockDiagonalMask
    ops.fmha = fmha
    xformers.ops = ops
    sys.modules.update({"xformers": xformers, "xformers.ops": ops, "xformers.ops.fmha": fmha})


def _install_timm_shim() -> None:
    from torch import nn

    class DropPath(nn.Module):
        def __init__(self, drop_prob: float = 0.0) -> None:
            super().__init__()
            self.drop_prob = drop_prob

        def forward(self, x):
            return x

    class Mlp(nn.Module):
        def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
            super().__init__()
            hidden_features = hidden_features or in_features
            out_features = out_features or in_features
            self.fc1 = nn.Linear(in_features, hidden_features)
            self.act = act_layer()
            self.fc2 = nn.Linear(hidden_features, out_features)
            self.drop = nn.Dropout(drop)

        def forward(self, x):
            return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))

    class Attention(nn.Module):
        def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0.0, proj_drop=0.0, **_kwargs):
            super().__init__()
            self.num_heads = num_heads
            self.scale = (dim // num_heads) ** -0.5
            self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
            self.attn_drop = nn.Dropout(attn_drop)
            self.proj = nn.Linear(dim, dim)
            self.proj_drop = nn.Dropout(proj_drop)

    class PatchEmbed(nn.Module):
        def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768, bias=True, **_kwargs):
            super().__init__()
            self.img_size = (img_size, img_size) if isinstance(img_size, int) else tuple(img_size)
            self.patch_size = (patch_size, patch_size) if isinstance(patch_size, int) else tuple(patch_size)
            self.num_patches = (self.img_size[0] // self.patch_size[0]) * (self.img_size[1] // self.patch_size[1])
            self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=self.patch_size, stride=self.patch_size, bias=bias)

        def forward(self, x):
            return self.proj(x).flatten(2).transpose(1, 2)

    timm = types.ModuleType("timm")
    timm_models = types.ModuleType("timm.models")
    timm_layers = types.ModuleType("timm.models.layers")
    timm_vt = types.ModuleType("timm.models.vision_transformer")
    timm_layers.DropPath = DropPath
    timm_vt.Mlp = Mlp
    timm_vt.Attention = Attention
    timm_vt.PatchEmbed = PatchEmbed
    sys.modules.update(
        {
            "timm": timm,
            "timm.models": timm_models,
            "timm.models.layers": timm_layers,
            "timm.models.vision_transformer": timm_vt,
        }
    )


def install_pixart_sigma_shims() -> None:
    """Install minimal mmcv/timm/xformers APIs required by official PixArtMS."""

    class Registry:
        def __init__(self, name: str) -> None:
            self.name = name
            self.modules = {}

        def register_module(self, name=None):
            def decorator(obj):
                self.modules[name or obj.__name__] = obj
                return obj

            return decorator

        def build(self, cfg, default_args=None):
            args = dict(default_args or {})
            args.update({key: value for key, value in cfg.items() if key != "type"})
            return self.modules[cfg["type"]](**args)

    mmcv = types.ModuleType("mmcv")
    mmcv_runner = types.ModuleType("mmcv.runner")
    mmcv_utils = types.ModuleType("mmcv.utils")
    mmcv_logging = types.ModuleType("mmcv.utils.logging")
    mmcv.Registry = Registry
    mmcv.mkdir_or_exist = lambda path: os.makedirs(path, exist_ok=True)
    mmcv.dump = lambda obj, path: pickle.dump(obj, open(path, "wb"))
    mmcv.load = lambda path: pickle.load(open(path, "rb"))
    mmcv_runner.get_dist_info = lambda: (0, 1)
    mmcv_logging.logger_initialized = {}
    sys.modules.update(
        {
            "mmcv": mmcv,
            "mmcv.runner": mmcv_runner,
            "mmcv.utils": mmcv_utils,
            "mmcv.utils.logging": mmcv_logging,
        }
    )
    if "timm" not in sys.modules and importlib.util.find_spec("timm") is None:
        _install_timm_shim()
    _install_xformers_shim()


def install_opensora_v12_shims(repo: str = "") -> None:
    """Install optional API shims needed by Open-Sora v1.2 STDiT3."""
    repo = repo or os.environ.get("SHAPEBALANCER_OPENSORA_REPO", "")

    class Registry:
        def __init__(self, name: str, *args, **kwargs) -> None:
            del args, kwargs
            self.name = name
            self.modules = {}

        def register_module(self, name=None, module=None, **_kwargs):
            if module is not None:
                self.modules[name or module.__name__] = module
                return module

            def decorator(obj):
                self.modules[name or obj.__name__] = obj
                return obj

            return decorator

        def build(self, cfg, default_args=None):
            args = dict(default_args or {})
            args.update({key: value for key, value in cfg.items() if key != "type"})
            return self.modules[cfg["type"]](**args)

    mmengine = types.ModuleType("mmengine")
    mmengine_registry = types.ModuleType("mmengine.registry")
    mmengine_registry.Registry = Registry
    mmengine.registry = mmengine_registry
    sys.modules.setdefault("mmengine", mmengine)
    sys.modules.setdefault("mmengine.registry", mmengine_registry)

    models = types.ModuleType("opensora.models")
    models.__path__ = [os.path.join(repo, "opensora", "models")]
    stdit = types.ModuleType("opensora.models.stdit")
    stdit.__path__ = [os.path.join(repo, "opensora", "models", "stdit")]
    sys.modules.setdefault("opensora.models", models)
    sys.modules.setdefault("opensora.models.stdit", stdit)

    class Booster:
        def __init__(self, *args, **kwargs) -> None:
            del args, kwargs

        def load_model(self, model, path, *args, **kwargs):
            del path, args, kwargs
            return model

    class GeneralCheckpointIO:
        def load_model(self, *_args, **_kwargs):
            raise RuntimeError("ColossalAI checkpoint loading is unavailable in the E1 STDiT3 smoke path")

    colossalai = types.ModuleType("colossalai")
    booster = types.ModuleType("colossalai.booster")
    checkpoint_io = types.ModuleType("colossalai.checkpoint_io")
    booster.Booster = Booster
    checkpoint_io.GeneralCheckpointIO = GeneralCheckpointIO
    colossalai.booster = booster
    colossalai.checkpoint_io = checkpoint_io
    sys.modules.update(
        {
            "colossalai": colossalai,
            "colossalai.booster": booster,
            "colossalai.checkpoint_io": checkpoint_io,
        }
    )
    if "timm" not in sys.modules and importlib.util.find_spec("timm") is None:
        _install_timm_shim()
    _install_xformers_shim()
