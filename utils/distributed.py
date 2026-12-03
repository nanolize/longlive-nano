import os
from datetime import timedelta
from functools import partial

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullStateDictConfig, FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy, StateDictType
from torch.distributed.fsdp.api import CPUOffload
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy, transformer_auto_wrap_policy


def fsdp_state_dict(model):
    config = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, config):
        return model.state_dict()


def fsdp_wrap(module, sharding_strategy="full", mixed_precision=False, wrap_strategy="size", min_num_params=int(5e7), transformer_module=None, cpu_offload=False):
    if wrap_strategy == "transformer":
        wrap_policy = partial(transformer_auto_wrap_policy, transformer_layer_cls=transformer_module)
    elif wrap_strategy == "size":
        wrap_policy = partial(size_based_auto_wrap_policy, min_num_params=min_num_params)
    else:
        raise ValueError(f"Invalid wrap strategy: {wrap_strategy}")

    os.environ["NCCL_CROSS_NIC"] = "1"
    strategies = {
        "full": ShardingStrategy.FULL_SHARD,
        "hybrid_full": ShardingStrategy.HYBRID_SHARD,
        "hybrid_zero2": ShardingStrategy._HYBRID_SHARD_ZERO2,
        "no_shard": ShardingStrategy.NO_SHARD,
    }
    precision = MixedPrecision(
        param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
        buffer_dtype=torch.float32, cast_forward_inputs=False) if mixed_precision else None
    return FSDP(
        module,
        auto_wrap_policy=wrap_policy,
        sharding_strategy=strategies[sharding_strategy],
        mixed_precision=precision,
        device_id=torch.cuda.current_device(),
        limit_all_gathers=True,
        use_orig_params=True,
        cpu_offload=CPUOffload(offload_params=cpu_offload),
        sync_module_states=False,
    )


def barrier():
    if dist.is_initialized():
        dist.barrier()


def launch_distributed_job(backend: str = "nccl"):
    env = os.environ
    rank, local_rank, world_size = int(env["RANK"]), int(env["LOCAL_RANK"]), int(env["WORLD_SIZE"])
    host, port = env["MASTER_ADDR"], int(env["MASTER_PORT"])
    if ":" in host:  # IPv6 literal
        host = f"[{host}]"
    dist.init_process_group(rank=rank, world_size=world_size, backend=backend,
                            init_method=f"tcp://{host}:{port}", timeout=timedelta(minutes=30))
    torch.cuda.set_device(local_rank)


def _summon_full_params(fsdp_module, writeback):
    # the FSDP class is looked up on every call, not bound at import
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    return FSDP.summon_full_params(fsdp_module, writeback=writeback)


class EMA_FSDP:
    # shadow: float32 CPU copies of the wrapped module's parameters, keyed by parameter name
    def __init__(self, fsdp_module: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {}
        self._init_shadow(fsdp_module)

    @torch.no_grad()
    def _init_shadow(self, fsdp_module):
        with _summon_full_params(fsdp_module, False):
            for name, param in fsdp_module.module.named_parameters():
                self.shadow[name] = param.detach().clone().float().cpu()

    @torch.no_grad()
    def update(self, fsdp_module):
        with _summon_full_params(fsdp_module, False):
            for name, param in fsdp_module.module.named_parameters():
                self.shadow[name].mul_(self.decay).add_(param.detach().float().cpu(), alpha=1. - self.decay)

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, sd):
        self.shadow = {k: v.clone() for k, v in sd.items()}

    def copy_to(self, fsdp_module):
        with _summon_full_params(fsdp_module, True):
            for name, param in fsdp_module.module.named_parameters():
                if name in self.shadow:
                    param.data.copy_(self.shadow[name].to(param.dtype, device=param.device))
