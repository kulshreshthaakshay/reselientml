"""Optional device telemetry with no synthetic fallback values."""

import warnings

import torch


class GPUMonitor:
    """Use UUIDs so CUDA_VISIBLE_DEVICES remapping does not swap telemetry."""

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.handle = None
        self.initialized = False
        self.attempted = False

    def _connect(self) -> None:
        self.attempted = True
        if self.enabled:
            try:
                import pynvml as nv
            except ImportError:
                return
            self.nv = nv
            try:
                nv.nvmlInit()
                self.initialized = True
                uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
                self.handle = nv.nvmlDeviceGetHandleByUUID(
                    uuid if uuid.startswith("GPU-") else "GPU-" + uuid
                )
            except (nv.NVMLError, AttributeError):
                self.handle = None

    def close(self) -> None:
        """Balance each successful NVML init, including failed handle lookups."""
        if self.initialized:
            try:
                self.nv.nvmlShutdown()
            except self.nv.NVMLError as exc:
                warnings.warn(f"NVML shutdown failed: {exc}", RuntimeWarning, stacklevel=2)
        self.initialized = False
        self.handle = None

    def sample(self, details: bool) -> dict:
        """Memory in bytes, temperature in Celsius, power in milliwatts."""
        if not self.enabled:
            return {}
        row = {
            "allocated_bytes": torch.cuda.memory_allocated(),
            "reserved_bytes": torch.cuda.memory_reserved(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        }
        if details and not self.attempted:
            self._connect()
        if self.handle and details:
            n = self.nv
            for key, fn in {
                "utilization_percent": lambda: n.nvmlDeviceGetUtilizationRates(self.handle).gpu,
                "temperature_c": lambda: n.nvmlDeviceGetTemperature(
                    self.handle, n.NVML_TEMPERATURE_GPU
                ),
                "power_mw": lambda: n.nvmlDeviceGetPowerUsage(self.handle),
            }.items():
                try:
                    row[key] = fn()
                except n.NVMLError:
                    continue
        return row
