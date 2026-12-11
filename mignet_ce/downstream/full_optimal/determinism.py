"""Set and record the execution settings for one Full Optimal worker."""

import os


def configure_training(seed, deterministic):
    import torch

    if deterministic:
        from mignet_ce.downstream.formal_protocol import reset_seed

        reset_seed(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_num_threads(1)


def training_environment(device):
    import torch

    cuda = device != "cpu"
    return {
        "device": torch.cuda.get_device_name(0) if cuda else "cpu",
        "device_capability": torch.cuda.get_device_capability(0) if cuda else None,
        "visible_device": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "threads": torch.get_num_threads(),
    }
