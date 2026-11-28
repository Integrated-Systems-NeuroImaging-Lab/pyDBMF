import warnings
try:
    from .app import AppSession
except ModuleNotFoundError:
    warnings.warn("Cannot load GUI modules")
    

__all__ = ["AppSession"]
__version__ = "0.1.0"