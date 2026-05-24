from pathlib import Path
import time

import torch
from thop import profile


def get_param_count(model):
    return sum(param.numel() for param in model.parameters())


def get_model_size_mb(model):
    size_bytes = 0
    for param in model.parameters():
        size_bytes += param.numel() * param.element_size()
    for buffer in model.buffers():
        size_bytes += buffer.numel() * buffer.element_size()
    return size_bytes / (1024 * 1024)


def get_flops(model, input_size, device):
    model = model.eval()
    sample = torch.randn(1, 3, input_size, input_size, device=device)
    flops, _ = profile(model, inputs=(sample,), verbose=False)
    return flops


def get_latency_ms(model, input_size, device, warmup_steps, timed_steps):
    model = model.to(device)
    model.eval()
    sample = torch.randn(1, 3, input_size, input_size, device=device)
    with torch.no_grad():
        for _ in range(warmup_steps):
            _ = model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start_time = time.perf_counter()
        for _ in range(timed_steps):
            _ = model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        end_time = time.perf_counter()
    total_ms = (end_time - start_time) * 1000.0
    return total_ms / timed_steps


def get_profile_data(model, config_data, device):
    bench_data = config_data["benchmark"]
    input_size = bench_data["input_size"]
    return {
        "params": get_param_count(model),
        "flops": get_flops(model, input_size, device),
        "latency_ms": get_latency_ms(
            model,
            input_size,
            device,
            bench_data["warmup_steps"],
            bench_data["timed_steps"],
        ),
        "model_size_mb": get_model_size_mb(model),
    }
