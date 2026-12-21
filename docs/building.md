# Build documentation

Build the Sphinx HTML documentation from the repository root:

```bash
pip install -e ".[docs]"
python -m sphinx -b html docs docs/_build/html
```

Open `docs/_build/html/index.html` in a browser.
