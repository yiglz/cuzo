"""Snapshot and restore of the process's native environment around a gmsh session.

``gmsh.initialize()`` changes the native environment of the host process, below Python's
``os.environ``:

- on Linux it appends the Python executable's directory to ``PATH`` and sets ``PYTHONPATH``;
- on Windows it does the same, but it also cuts ``PATH`` to about 256 characters, so directories
  such as ``System32\\WindowsPowerShell\\v1.0`` drop out.

Child processes inherit the native block. As a result, a program that embeds cuzo and then
starts a program by its bare name (for example ``powershell``) fails with ``WinError 2``, although
``os.environ`` and ``shutil.which`` still show the old values. ``gmsh_session`` takes a snapshot
before ``initialize`` and restores it right after, so gmsh's change never reaches the caller.

This is process plumbing, not numerics: no mesh or result depends on it.
"""

import ctypes
import ctypes.util
import logging
import sys

logger = logging.getLogger(__name__)

Snapshot = dict[str, str]


def _windows_read() -> Snapshot:
    k = ctypes.windll.kernel32  # type: ignore[attr-defined]
    k.GetEnvironmentStringsW.restype = ctypes.c_void_p
    k.FreeEnvironmentStringsW.argtypes = [ctypes.c_void_p]
    block = k.GetEnvironmentStringsW()
    out: Snapshot = {}
    off = 0
    try:
        while True:
            entry = ctypes.wstring_at(block + off)
            if not entry:
                break
            off += (len(entry) + 1) * 2
            i = entry.find("=", 1)  # names like "=C:" (drive cwd) start with "="
            if i > 0:
                out[entry[:i]] = entry[i + 1:]
    finally:
        k.FreeEnvironmentStringsW(block)
    return out


def _windows_set(name: str, value: str | None) -> None:
    k = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    k.SetEnvironmentVariableW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p]
    if not k.SetEnvironmentVariableW(name, value):
        raise OSError(ctypes.get_last_error(), f"SetEnvironmentVariableW({name!r}) failed")


def _libc() -> ctypes.CDLL:
    return ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)


def _posix_read() -> Snapshot:
    environ = ctypes.POINTER(ctypes.c_char_p).in_dll(_libc(), "environ")
    out: Snapshot = {}
    i = 0
    while environ[i]:
        name, _, value = environ[i].decode("utf-8", "surrogateescape").partition("=")
        out[name] = value
        i += 1
    return out


def _posix_set(name: str, value: str | None) -> None:
    libc = _libc()
    key = name.encode("utf-8", "surrogateescape")
    rc = libc.unsetenv(key) if value is None else libc.setenv(key, value.encode("utf-8", "surrogateescape"), 1)
    if rc != 0:
        raise OSError(ctypes.get_errno(), f"setenv/unsetenv({name!r}) failed")


def snapshot() -> Snapshot | None:
    """The native environment as a dict, or None if it cannot be read on this platform."""
    try:
        return _windows_read() if sys.platform == "win32" else _posix_read()
    except (OSError, AttributeError, ValueError) as exc:
        logger.debug("native environment not readable (%s); gmsh's changes are not undone", exc)
        return None


def restore(before: Snapshot | None) -> list[str]:
    """Set the native environment back to ``before``; returns the names that were changed.

    Only names that differ are touched: names added since are removed, and changed or removed
    names get their old value back. On Windows, names compare case-insensitively, as the OS does.
    """
    if before is None:
        return []
    now = snapshot()
    if now is None:
        return []
    fold = (lambda n: n.upper()) if sys.platform == "win32" else (lambda n: n)
    old = {fold(n): (n, v) for n, v in before.items()}
    new = {fold(n): (n, v) for n, v in now.items()}
    setter = _windows_set if sys.platform == "win32" else _posix_set
    changed = []
    for key in sorted(set(old) | set(new)):
        o, n = old.get(key), new.get(key)
        if o is not None and n is not None and o[1] == n[1]:
            continue
        name = (o or n)[0]  # type: ignore[index]
        try:
            setter(name, None if o is None else o[1])
            changed.append(name)
        except OSError as exc:
            logger.warning("could not restore the native environment variable %s after gmsh: %s", name, exc)
    if changed:
        logger.debug("native environment restored after gmsh: %s", ", ".join(changed))
    return changed
