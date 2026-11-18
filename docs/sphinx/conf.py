"""Sphinx configuration of the PhysioPain documentation.

Build:  cd docs/sphinx  &&  sphinx-build -b html . _build/html
        (or: make html  /  make.bat html on Windows)
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))  # so that autodoc can import audit, signals, survey, ...

project = "PhysioPain"
author = "PhysioPain thesis project"
copyright = "2026"
release = "1.0"

extensions = [
    "sphinx.ext.autodoc",       # API pages from the docstrings
    "sphinx.ext.napoleon",      # NumPy-style "Parameters / Returns" sections
    "sphinx.ext.mathjax",       # LaTeX formulas
    "sphinx.ext.viewcode",      # "[source]" links to the highlighted code
    "sphinx.ext.autosectionlabel",
    "myst_parser",              # the Markdown documents in docs/
    "sphinx_copybutton",
]

autosectionlabel_prefix_document = True
autodoc_default_options = {"members": True, "undoc-members": True, "show-inheritance": True,
                           "member-order": "bysource"}
autodoc_typehints = "description"
autodoc_typehints_format = "short"
napoleon_numpy_docstring = True
napoleon_google_docstring = False
myst_enable_extensions = ["dollarmath", "colon_fence"]
myst_heading_anchors = 3
suppress_warnings = ["myst.header", "myst.xref_missing", "autosectionlabel.*"]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build"]

html_theme = "furo"
html_title = "PhysioPain — documentation"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
mathjax3_config = {"tex": {"macros": {"IBI": r"\mathrm{IBI}"}}}
