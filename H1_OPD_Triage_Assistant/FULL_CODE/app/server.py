"""Compatibility alias delegating to ``FULL_CODE/app/main.py``."""
from app.main import AppContext, DEMO_PRESETS, main, make_handler

__all__ = ["AppContext", "DEMO_PRESETS", "main", "make_handler"]

if __name__ == "__main__":
    main()
