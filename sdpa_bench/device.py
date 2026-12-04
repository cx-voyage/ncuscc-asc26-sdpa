"""Best-effort collection of the environment facts the task requires.

The problem statement asks for CPU model and architecture, physical/logical
core counts, RAM, OS, Python/NumPy versions, BLAS implementation and version,
available cores, thread limits, power mode/source and the thread environment
variables.  Everything that can be read without extra dependencies is read
here; anything that cannot be read reliably is left as ``None`` and must be
filled in by the CLI flags or by hand in the report.

This module is descriptive only: nothing here changes the measurements.
"""

from __future__ import annotations

import ctypes
import os
import platform
import sys


def _windows_cpu_name():
    try:
        import winreg

        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        )
        with key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except Exception:
        return None


def _windows_physical_cores():
    """Count physical packages/cores via GetLogicalProcessorInformation."""
    try:
        kernel32 = ctypes.windll.kernel32
        length = ctypes.c_ulong(0)
        # first call only asks for the required buffer size
        kernel32.GetLogicalProcessorInformation(None, ctypes.byref(length))
        if length.value == 0:
            return None
        buf = (ctypes.c_char * length.value)()
        if not kernel32.GetLogicalProcessorInformation(buf, ctypes.byref(length)):
            return None

        class SLPI(ctypes.Structure):
            _fields_ = [
                ("ProcessorMask", ctypes.c_size_t),
                ("Relationship", ctypes.c_int),
                ("_pad", ctypes.c_int),
                ("_data", ctypes.c_byte * 16),
            ]

        n = length.value // ctypes.sizeof(SLPI)
        arr = (SLPI * n).from_buffer(buf)
        return sum(1 for i in range(n) if arr[i].Relationship == 0)
    except Exception:
        return None


def _windows_ram_gb():
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return round(stat.ullTotalPhys / 1024 ** 3, 2)
    except Exception:
        pass
    return None


def _windows_power():
    """Return (power_source, battery_percent) using GetSystemPowerStatus."""
    try:
        class SYSTEM_POWER_STATUS(ctypes.Structure):
            _fields_ = [
                ("ACLineStatus", ctypes.c_ubyte),
                ("BatteryFlag", ctypes.c_ubyte),
                ("BatteryLifePercent", ctypes.c_ubyte),
                ("Reserved1", ctypes.c_ubyte),
                ("BatteryLifeTime", ctypes.c_ulong),
                ("BatteryFullLifeTime", ctypes.c_ulong),
            ]

        st = SYSTEM_POWER_STATUS()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(st)):
            source = {0: "battery", 1: "ac", 255: "unknown"}.get(st.ACLineStatus)
            percent = st.BatteryLifePercent if st.BatteryLifePercent != 255 else None
            return source, percent
    except Exception:
        pass
    return None, None


def _linux_cpu_name():
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return None


def _blas_info():
    """Extract the BLAS name/version from the NumPy build configuration."""
    try:
        import numpy as np

        info = {}
        try:
            cfg = np.show_config(mode="dicts")
            blas = cfg.get("Build Dependencies", {}).get("blas", {})
            info = {
                "name": blas.get("name"),
                "version": blas.get("version"),
                "openblas_configuration": blas.get("openblas configuration"),
                "detection": blas.get("detection method"),
            }
        except Exception:
            text = str(getattr(np, "__config__", ""))
            info = {"raw": text[:800]}
        try:
            from numpy._core._multiarray_umath import __cpu_features__

            info["cpu_features_used"] = sorted(
                k for k, v in __cpu_features__.items() if v
            )[:12]
        except Exception:
            pass
        return info
    except Exception as exc:  # pragma: no cover
        return {"error": repr(exc)}


def _affinity():
    try:
        if hasattr(os, "sched_getaffinity"):
            return sorted(os.sched_getaffinity(0))
    except Exception:
        pass
    return None


def collect(threads=None, device_label=None, power_mode=None, power_source=None,
            environment=None):
    import numpy as np

    is_windows = sys.platform.startswith("win")
    cpu_name = _windows_cpu_name() if is_windows else _linux_cpu_name()
    physical = _windows_physical_cores() if is_windows else None
    ram_gb = _windows_ram_gb() if is_windows else None
    detected_source, battery = (_windows_power() if is_windows else (None, None))

    thread_vars = {}
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "MKL_CBWR",
    ):
        thread_vars[var] = os.environ.get(var)

    return {
        "device_label": device_label,
        "cpu": {
            "model": cpu_name,
            "architecture": platform.machine(),
            "physical_cores": physical,
            "logical_threads": os.cpu_count(),
            "max_clock_mhz": None,
            "ram_gb": ram_gb,
        },
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "platform": platform.platform(),
        },
        "software": {
            "python": sys.version.split()[0],
            "python_implementation": platform.python_implementation(),
            "numpy": np.__version__,
            "blas": _blas_info(),
        },
        "threading": {
            "requested_threads": threads,
            "affinity": _affinity(),
            "env": thread_vars,
        },
        "power": {
            "declared_mode": power_mode,
            "declared_source": power_source,
            "detected_source": detected_source,
            "battery_percent": battery,
        },
        "environment": environment,
        "cwd": os.getcwd(),
    }
