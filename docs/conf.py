import inspect
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information
project = "PyHeston"
copyright = "2026, Lorenzo Guerini"
author = "Lorenzo Guerini"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.linkcode",
    "sphinx_copybutton",
    "numpydoc",
    "sphinx_design",
    "myst_parser",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
autosummary_generate = True

# List of methods to inlcude in the documentation
common = ["price", "price_from_delta", "greeks"]
distribution = ["pdf", "cdf", "ppf"]
full = common + distribution

autosummary_context = {
    "api_methods": {
        "pyheston.HestonBase": full,
        "pyheston.HestonChebyshev": full + ["fit_single"],
        "pyheston.HestonQuadrature": full,
        "pyheston.HestonCOS": common + ["price_fft"],
        "pyheston.HestonFilonAdaptive": common,
        "pyheston_gpu.HestonChebyshevGPU": full + ["fit_single"],
        "pyheston_gpu.HestonQuadratureGPU": full,
    },
}

from pyheston import (
    HestonBase,
    HestonChebyshev,
    HestonQuadrature,
    HestonCOS,
    HestonFilonAdaptive,
)
from pyheston_gpu import HestonChebyshevGPU, HestonQuadratureGPU

classes = {
    "pyheston.HestonBase": HestonBase,
    "pyheston.HestonChebyshev": HestonChebyshev,
    "pyheston.HestonQuadrature": HestonQuadrature,
    "pyheston.HestonCOS": HestonCOS,
    "pyheston.HestonFilonAdaptive": HestonFilonAdaptive,
    "pyheston_gpu.HestonChebyshevGPU": HestonChebyshevGPU,
    "pyheston_gpu.HestonQuadratureGPU": HestonQuadratureGPU,
}


def defining_class(cls, method):
    return next(base for base in cls.__mro__ if method in vars(base))


public_names = {cls: name for name, cls in classes.items()}

autosummary_context["method_owners"] = {
    name: {
        method: public_names[defining_class(cls, method)]
        for method in autosummary_context["api_methods"][name]
    }
    for name, cls in classes.items()
}

numpydoc_show_class_members = False

autodoc_default_options = {"show-inheritance": True}
autodoc_mock_imports = ["cupy", "cupyx"]

# If true, '()' will be appended to :func: etc. cross-reference text.
add_function_parentheses = False

# Ensure all our internal links work
nitpicky = True
nitpick_ignore = [
    ("py:class", "numpy.ndarray"),
    ("py:class", "abc.ABC"),
    ("py:obj", "abc.ABC"),
]

# sphinx-copybutton configurations
copybutton_prompt_text = r">>> |\.\.\. |\$ |In \[\d*\]: | {2,5}\.{3,}: | {5,8}: "
copybutton_prompt_is_regexp = True


def linkcode_resolve(domain, info):
    """Return a GitHub URL for a documented Python object."""
    if domain != "py":
        return None

    module = sys.modules.get(info["module"])
    if module is None:
        return None

    obj = module
    try:
        for part in info["fullname"].split("."):
            obj = getattr(obj, part)
        obj = inspect.unwrap(obj)
        source_file = inspect.getsourcefile(obj)
        source, start_line = inspect.getsourcelines(obj)
        relative_path = Path(source_file).resolve().relative_to(project_root)
    except (AttributeError, OSError, TypeError, ValueError):
        return None

    path = relative_path.as_posix()
    end_line = start_line + len(source) - 1
    return (
        "https://github.com/lollo1605/pyheston/blob/main/"
        f"{path}#L{start_line}-L{end_line}"
    )


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "pydata_sphinx_theme"
html_title = "PyHeston documentation"
html_static_path = ["_static"]
html_show_sourcelink = False
html_theme_options = {"logo": {"text": project}}
html_css_files = ["custom.css"]
exclude_patterns = ["_build"]
