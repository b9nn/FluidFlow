"""Shim: the shared methods now live in pipeline/paper_methods.py.

Exploratory scripts that `import paper_methods` get that module, unchanged.
"""
import importlib.util
import os
import sys

_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'pipeline', 'paper_methods.py')
_spec = importlib.util.spec_from_file_location('paper_methods', _path)
_module = importlib.util.module_from_spec(_spec)
sys.modules['paper_methods'] = _module
_spec.loader.exec_module(_module)
