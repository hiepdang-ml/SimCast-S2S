import os
from typing import Literal

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel


class DistributedRuntime:
    """Select the compute device and distributed backend for a torchrun process."""

    @staticmethod
    def setup(device: Literal["auto", "cpu", "cuda"] = "auto") -> int:
        local_rank: int = int(os.environ["LOCAL_RANK"])
        use_cuda: bool = device == "cuda" or (device == "auto" and torch.cuda.is_available())
        if use_cuda:
            if not torch.cuda.is_available() or local_rank >= torch.cuda.device_count():
                raise RuntimeError(f"CUDA device {local_rank} is unavailable")
            torch.cuda.set_device(local_rank)
        backend: str = "nccl" if use_cuda else "gloo"
        dist.init_process_group(backend=backend, init_method="env://")
        if dist.get_rank() == 0:
            print(f"Distributed backend: {backend}, device: {'cuda' if use_cuda else 'cpu'}")
        return local_rank

    @staticmethod
    def device_for_rank(local_rank: int) -> torch.device:
        if dist.is_initialized():
            use_cuda: bool = dist.get_backend() == "nccl"
        else:
            use_cuda = torch.cuda.is_available()
        return torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")

    @staticmethod
    def wrap_model(model: nn.Module, device: torch.device) -> DistributedDataParallel:
        model = model.to(device)
        if device.type == "cuda":
            assert device.index is not None
            return DistributedDataParallel(
                module=model, device_ids=[device.index], output_device=device.index,
                broadcast_buffers=False,
            )
        return DistributedDataParallel(module=model, broadcast_buffers=False)

    @staticmethod
    def average(tensor: torch.Tensor) -> None:
        """Reduce a floating-point metric in place on either Gloo or NCCL."""
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor.div_(dist.get_world_size())

    @staticmethod
    def cleanup() -> None:
        if dist.is_initialized():
            dist.destroy_process_group()
