"""Process memory from /proc/self/status (Linux). reset_peak() makes VmHWM measure one phase on its own."""


def _status_mb(field):
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1]) / 1024
    raise KeyError(field)


def rss_mb():
    """Resident set now, MB."""
    return _status_mb("VmRSS")


def peak_mb():
    """Peak resident set since the last reset_peak(), MB."""
    return _status_mb("VmHWM")


def reset_peak():
    """Reset VmHWM to the current RSS (Linux >= 4.0)."""
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")


def malloc_trim():
    """Return free heap to the OS (glibc), so later growth shows up in RSS at once instead of reusing free pages."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass
