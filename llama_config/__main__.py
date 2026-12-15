from __future__ import annotations

import sys


def main() -> int:
    if "--version" in sys.argv:
        from . import __version__

        print(f"llama-config {__version__}")
        return 0
    if "--check" in sys.argv:
        from .core.service import AppService

        service = AppService()
        service.detect_hardware()
        print(f"GPU: {service.hardware.gpu_name}")
        print(f"VRAM: {service.hardware.vram_gb:.1f} GB")
        print(f"RAM: {service.hardware.ram_gb:.1f} GB")
        print(f"CPU: {service.hardware.cpu_cores} cores")
        print(f"llama-server: {service.help.resolve_binary() or '未找到'}")
        print(f"预设存储: {service.presets.path}")
        return 0

    from .ui.main_window import run

    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
