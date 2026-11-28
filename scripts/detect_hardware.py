"""Standalone hardware & acceleration backend inspection utility."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import AppSettings
from backend.app.hardware.device_manager import DeviceManager


def main() -> None:
    settings = AppSettings()
    dm = DeviceManager(settings)
    snap = dm.refresh_hardware()
    plans = dm.build_execution_plans()

    print("=== Hardware Detection Summary ===")
    print(f"OS           : {snap.os_name} ({snap.os_version})")
    print(f"Python       : {snap.python_version}")
    print(f"CPU          : {snap.cpu_model} ({snap.physical_cores}P/{snap.logical_cores}T)")
    print(f"System RAM   : {snap.available_ram_mb} MB free / {snap.total_ram_mb} MB total")
    print(f"Disk Free    : {snap.storage_free_gb} GB")
    print(f"GPU Available: {snap.gpu_available}")
    for g in snap.gpus:
        print(
            f"  GPU[{g.index}]: {g.name} | Vendor={g.vendor} | VRAM={g.total_vram_mb}MB "
            f"| CUDA={g.cuda_compatible} | Vulkan={g.vulkan_supported} | DirectML={g.directml_supported}"
        )
    print(f"Backends     : {snap.compatible_backends}")
    print("\n=== Planned Component Execution ===")
    for name, plan in plans.items():
        print(f"  {name:10s} -> device={plan.selected_device} backend={plan.backend} ngl={plan.gpu_layers} threads={plan.threads}")


if __name__ == "__main__":
    main()

