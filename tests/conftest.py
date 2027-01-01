import os
import torch

VRAM_GB_PER_WORKER = 1.5
MAX_CUDA_WORKERS = 16
MAX_MPS_WORKERS = 8
MAX_CPU_WORKERS = 16

def pytest_configure(config):
    if os.environ.get('PYTEST_XDIST_WORKER'):
        torch.set_num_threads(1)

def pytest_xdist_auto_num_workers(config):
    cpus = os.cpu_count() or 4

    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        vram_cap = int(vram_gb // VRAM_GB_PER_WORKER)
        return max(1, min(cpus, vram_cap, MAX_CUDA_WORKERS))

    if torch.backends.mps.is_available():
        return min(cpus, MAX_MPS_WORKERS)

    return min(cpus, MAX_CPU_WORKERS)
