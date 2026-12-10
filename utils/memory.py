import torch


def get_current_gpu() -> torch.device:
    if torch.cuda.is_available():
        return torch.device(f"cuda:{torch.cuda.current_device()}")
    return torch.device("cpu")


def get_cuda_free_memory_gb(device=None) -> float:
    if device is None:
        device = get_current_gpu()
    stats = torch.cuda.memory_stats(device)
    bytes_free_cuda, _ = torch.cuda.mem_get_info(device)
    bytes_inactive = stats.get("reserved_bytes.all.current", 0) - stats.get("active_bytes.all.current", 0)
    return (bytes_free_cuda + bytes_inactive) / (1024 ** 3)


class DynamicSwapInstaller:
    @staticmethod
    def _install_module(module: torch.nn.Module, **kwargs):
        orig_cls = module.__class__
        module.__dict__["_orig_cls"] = orig_cls

        def _getattr(self, name: str):
            params = self.__dict__.get("_parameters")
            if params is not None and name in params:
                p = params[name]
                if p is None:
                    return None
                if p.__class__ == torch.nn.Parameter:
                    return torch.nn.Parameter(p.to(**kwargs), requires_grad=p.requires_grad)
                return p.to(**kwargs)
            bufs = self.__dict__.get("_buffers")
            if bufs is not None and name in bufs:
                return bufs[name].to(**kwargs)
            return super(orig_cls, self).__getattr__(name)

        module.__class__ = type("DynamicSwap_" + orig_cls.__name__, (orig_cls,), {"__getattr__": _getattr})

    @staticmethod
    def install_model(model: torch.nn.Module, **kwargs):
        if "device" in kwargs:
            model._dynamic_swap_device = torch.device(kwargs["device"])
        for m in model.modules():
            DynamicSwapInstaller._install_module(m, **kwargs)
