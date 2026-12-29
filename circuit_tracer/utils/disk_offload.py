import atexit
import os
import tempfile
from typing import Literal

from torch import nn
from safetensors.torch import load_file, save_file

_offload_files = set()

_TEMP_PREFIX = "safetensors-offload-YqKRr8m3-"


@atexit.register
def cleanup_offload_files():
    for f in _offload_files:
        if os.path.exists(f):
            os.remove(f)


def cleanup_all_offload_files():
    temp_dir = tempfile.gettempdir()
    n_removed = 0
    for f in os.listdir(temp_dir):
        if f.startswith(_TEMP_PREFIX):
            os.remove(os.path.join(temp_dir, f))
            n_removed += 1
    return n_removed


def disk_offload_module(module):
    org_device = next(module.parameters()).device
    state_dict = module.state_dict()
    # Non-persistent buffers are not in the state dict (e.g. Gemma's embed_scale in transformers
    # v5), so keep them on the CPU instead of losing them to the meta device
    extra_buffers = {
        name: buffer.to("cpu") for name, buffer in module.named_buffers() if name not in state_dict
    }
    with tempfile.NamedTemporaryFile(prefix=_TEMP_PREFIX, delete=False) as f:
        save_file(state_dict, f.name)
        _offload_files.add(f.name)

    module.to(device="meta")

    def reload_handle(device=None):
        target_device = str(device or org_device)
        module.load_state_dict(load_file(f.name, device=target_device), assign=True)
        for name, buffer in extra_buffers.items():
            submodule_name, _, buffer_name = name.rpartition(".")
            module.get_submodule(submodule_name).register_buffer(
                buffer_name, buffer.to(target_device), persistent=False
            )
        os.remove(f.name)
        _offload_files.remove(f.name)

    return reload_handle


def cpu_offload_module(module):
    org_device = next(module.parameters()).device
    module.to(device="cpu")

    def reload_handle():
        module.to(device=org_device)

    return reload_handle


def offload_modules(
    modules: list | nn.Module | nn.ModuleList | nn.ModuleDict | nn.Sequential,
    offload_type: Literal["cpu", "disk"],
) -> list:
    """Offload one or more modules to CPU or disk.

    Args:
        modules: A single module, list of modules, or PyTorch module container
                 (ModuleList, ModuleDict, Sequential)
        offload_type: Type of offload - "cpu" or "disk"

    Returns:
        List of reload handles, one per module
    """
    offload_fn = disk_offload_module if offload_type == "disk" else cpu_offload_module

    if isinstance(modules, nn.ModuleDict):
        mods = modules.values()
    elif isinstance(modules, (list, nn.ModuleList, nn.Sequential)):
        mods = modules
    else:
        mods = [modules]
    return [offload_fn(module) for module in mods]
