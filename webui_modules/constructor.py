"""Совместимый фасад конструктора Qwen Image Edit.

Реализация разделена на небольшие модули:
constructor_state, constructor_ai, constructor_images,
constructor_generation и constructor_ui.
"""
from .constructor_ui import create_constructor_tab
from .constructor_generation import run_constructor_generation

__all__ = ["create_constructor_tab", "run_constructor_generation"]
