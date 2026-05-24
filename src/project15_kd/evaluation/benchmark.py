from project15_kd.models.profiling import get_profile_data


def get_benchmark_data(model, config_data, device):
    return get_profile_data(model, config_data, device)
