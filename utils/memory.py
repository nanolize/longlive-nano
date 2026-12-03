# Copied from https://github.com/lllyasviel/FramePack/tree/main/demo_utils
# Apache-2.0 License
# By lllyasviel
import torch

cpu = torch.device('cpu')
gpu = torch.device(f'cuda:{torch.cuda.current_device()}')
gpu_complete_modules = []

_BACKUP_KEY = 'forge_backup_original_class'


class DynamicSwapInstaller:
    # Swaps each module's class for a subclass whose parameter/buffer lookups return copies
    # moved with .to(**kwargs), so the stored weights can stay on another device.
    @staticmethod
    def _install_module(module: torch.nn.Module, **kwargs):
        base = type(module)
        module.__dict__[_BACKUP_KEY] = base

        def swapped_getattr(self, name: str):
            params = self.__dict__.get('_parameters', {})
            if name in params:
                value = params[name]
                if value is None:
                    return None
                moved = value.to(**kwargs)
                if type(value) is torch.nn.Parameter:
                    moved = torch.nn.Parameter(moved, requires_grad=value.requires_grad)
                return moved
            buffers = self.__dict__.get('_buffers', {})
            if name in buffers:
                return buffers[name].to(**kwargs)
            return super(base, self).__getattr__(name)

        module.__class__ = type('DynamicSwap_' + base.__name__, (base,), {'__getattr__': swapped_getattr})

    @staticmethod
    def _uninstall_module(module: torch.nn.Module):
        if _BACKUP_KEY in module.__dict__:
            module.__class__ = module.__dict__.pop(_BACKUP_KEY)

    @staticmethod
    def install_model(model: torch.nn.Module, **kwargs):
        for module in model.modules():
            DynamicSwapInstaller._install_module(module, **kwargs)

    @staticmethod
    def uninstall_model(model: torch.nn.Module):
        for module in model.modules():
            DynamicSwapInstaller._uninstall_module(module)


def fake_diffusers_current_device(model: torch.nn.Module, target_device: torch.device):
    if hasattr(model, 'scale_shift_table'):
        model.scale_shift_table.data = model.scale_shift_table.data.to(target_device)
        return
    for module in model.modules():
        if hasattr(module, 'weight'):
            module.to(target_device)
            return


def get_cuda_free_memory_gb(device=None):
    device = gpu if device is None else device
    stats = torch.cuda.memory_stats(device)
    reserved_idle = stats['reserved_bytes.all.current'] - stats['active_bytes.all.current']
    return (torch.cuda.mem_get_info(device)[0] + reserved_idle) / (1024 ** 3)


def log_gpu_memory(stage: str, device=None, rank=0):
    free_gb = get_cuda_free_memory_gb(device)
    total_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    print(f"[rank {rank}] [GPU Memory][{stage}] Used: {total_gb - free_gb:.2f} GB | Free: {free_gb:.2f} GB | Total: {total_gb:.2f} GB")


def _move_until(model, memory_device, destination, enough):
    # moves weight-bearing submodules one by one and stops as soon as enough(free_gb) holds
    for module in model.modules():
        if enough(get_cuda_free_memory_gb(memory_device)):
            break
        if hasattr(module, 'weight'):
            module.to(device=destination)
    else:
        model.to(device=destination)
    torch.cuda.empty_cache()


def move_model_to_device_with_memory_preservation(model, target_device, preserved_memory_gb=0):
    print(f'Moving {model.__class__.__name__} to {target_device} with preserved memory: {preserved_memory_gb} GB')
    _move_until(model, target_device, target_device, lambda free: free <= preserved_memory_gb)


def offload_model_from_device_for_memory_preservation(model, target_device, preserved_memory_gb=0):
    print(f'Offloading {model.__class__.__name__} from {target_device} to preserve memory: {preserved_memory_gb} GB')
    _move_until(model, target_device, cpu, lambda free: free >= preserved_memory_gb)


def unload_complete_models(*args):
    for model in gpu_complete_modules + list(args):
        model.to(device=cpu)
        print(f'Unloaded {model.__class__.__name__} as complete.')
    gpu_complete_modules.clear()
    torch.cuda.empty_cache()


def load_model_as_complete(model, target_device, unload=True):
    if unload:
        unload_complete_models()
    model.to(device=target_device)
    print(f'Loaded {model.__class__.__name__} to {target_device} as complete.')
    gpu_complete_modules.append(model)
