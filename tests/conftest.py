import sys
import types
from types import SimpleNamespace

import pytest


@pytest.fixture
def fake_torch(monkeypatch):
    """Install a stand-in ``torch`` module so probes run without a GPU.

    Returns a factory: ``fake_torch(vram_gib=[24, 24])`` fakes a node with
    two 24 GiB GPUs.
    """
    def install(vram_gib=(), nccl=True):
        torch = types.ModuleType("torch")
        props = [SimpleNamespace(total_memory=int(g * 1024**3), name="Fake GPU",
                                 major=8, minor=0) for g in vram_gib]
        torch.cuda = SimpleNamespace(
            is_available=lambda: bool(props),
            device_count=lambda: len(props),
            get_device_properties=lambda i: props[i],
        )
        torch.distributed = SimpleNamespace(is_nccl_available=lambda: nccl)
        monkeypatch.setitem(sys.modules, "torch", torch)
        return torch

    return install
