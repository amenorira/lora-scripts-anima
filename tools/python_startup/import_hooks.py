"""Dispatch training patches in registration order after normal imports."""
import builtins
from functools import wraps
import sys


def watch_imports(flag, names, patch):
    """A patch returns False to wait for a manually loaded module to finish."""
    if not names or getattr(builtins, flag, False):
        return
    current = builtins.__import__
    register = getattr(current, "_anima_register", None)
    if register is None:
        pending = []
        busy = False

        def dispatch():
            nonlocal busy
            if busy:
                return
            busy = True
            try:
                for entry in tuple(pending):
                    name, callback = entry
                    module = sys.modules.get(name)
                    if module is None or getattr(getattr(module, "__spec__", None), "_initializing", False):
                        continue
                    if callback(name, module) is not False:
                        pending.remove(entry)
                if not pending and builtins.__import__ is importing:
                    builtins.__import__ = current
            finally:
                busy = False

        @wraps(current)
        def importing(*args, **kwargs):
            result = current(*args, **kwargs)
            dispatch()
            return result

        def register(targets, callback):
            pending.extend((name, callback) for name in targets)
            dispatch()

        importing._anima_register = register
        builtins.__import__ = importing
    setattr(builtins, flag, True)
    register(names, patch)
