import inspect
import sys
from pathlib import Path

# -- Project setup ----------------------------------------------------------

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

project = "PyHeston"
copyright = "2026, Lorenzo Guerini"
author = "Lorenzo Guerini"

# -- General configuration --------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.linkcode",
    "sphinx_copybutton",
    "numpydoc",
    "sphinx_design",
    "sphinx_sitemap",
]

source_suffix = ".rst"
templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# -- API documentation ------------------------------------------------------

autosummary_generate = True
numpydoc_show_class_members = False
autoclass_content = "both"
autodoc_default_options = {"show-inheritance": True}

# Methods exposed in the generated API pages.
common = ["price", "price_from_delta", "greeks"]
distribution = ["pdf", "cdf", "ppf"]
full = common + distribution

api_methods = {
    "pyheston.HestonBase": full,
    "pyheston.HestonChebyshev": full + ["fit"],
    "pyheston.HestonQuadrature": full,
    "pyheston.HestonCOS": common + ["price_fft"],
    "pyheston.HestonFilonAdaptive": common,
    "pyheston_gpu.HestonChebyshevGPU": full + ["fit"],
    "pyheston_gpu.HestonQuadratureGPU": full,
}

# Identify the class defining each method, including inherited methods.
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
    """Return the class that defines a method in the MRO."""
    for base in cls.__mro__:
        if method in vars(base):
            return base
    raise ValueError(f"Method not found: {cls.__name__}.{method}")


public_names = {cls: name for name, cls in classes.items()}

method_owners = {
    name: {
        method: public_names[defining_class(cls, method)]
        for method in api_methods[name]
    }
    for name, cls in classes.items()
}

autosummary_context = {
    "api_methods": api_methods,
    "method_owners": method_owners,
}

# -- Cross-references -------------------------------------------------------

add_function_parentheses = False

# Warn about unresolved references, except known external types.
nitpicky = True
nitpick_ignore = [
    ("py:class", "numpy.ndarray"),
    ("py:class", "abc.ABC"),
    ("py:obj", "abc.ABC"),
]

# -- Source code links ------------------------------------------------------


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


# -- HTML output ------------------------------------------------------------

html_baseurl = "https://lollo1605.github.io/pyheston/"
sitemap_url_scheme = "{link}"  # No language or version subdirectory.

html_theme = "pydata_sphinx_theme"
html_title = "PyHeston documentation"
html_theme_options = {"logo": {"text": project}}

html_static_path = ["_static"]
html_extra_path = ["_extra"]
html_css_files = ["custom.css"]
html_show_sourcelink = False

# Remove Python/IPython prompts from copied code blocks.
copybutton_prompt_text = r">>> |\.\.\. |\$ |In \[\d*\]: | {2,5}\.{3,}: | {5,8}: "
copybutton_prompt_is_regexp = True
