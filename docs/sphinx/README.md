# Sphinx documentation

    pip install -r requirements-docs.txt
    cd docs/sphinx
    sphinx-build -b html . _build/html        # or: make html  (Windows: make.bat)

Open `_build/html/index.html`. Formulas are rendered by MathJax (loaded from the internet).

- `methods/` – formulas and decisions of every step (written by hand)
- `api/` – modules and functions, generated from the docstrings (rebuild after changing the code)
- `guides/` – the Markdown documents of `docs/`
