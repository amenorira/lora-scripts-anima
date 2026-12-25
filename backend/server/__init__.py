import importlib


def __getattr__(name: str):
    if name == "app":
        return importlib.import_module(".application", __name__).app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
