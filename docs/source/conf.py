# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information ----------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

from importlib.metadata import version as package_version
from typing import Any

from sphinx.application import Sphinx
from sphinx.util import inspect as sphinx_inspect

project = "cubie"
copyright = "2025, Chris Cameron"
author = "Chris Cameron"
release = package_version("cubie")

# -- General configuration --------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx_rtd_theme",
]

templates_path = ["_templates"]
exclude_patterns = []

# -- Options for HTML output ------------------------------------------
html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_favicon = "_static/brand/favicon.svg"
html_logo = "_static/brand/cubie-lockup-dark.svg"
html_title = project
html_theme_options = {
    # Toc options
    'navigation_depth': 4,
    'collapse_navigation': False,
    'titles_only': True,
    # The lockup already spells out the project name.
    'logo_only': True,
    'style_nav_header_background': '#141821',
}
# -- Extension configuration ------------------------------------------
# autodoc
autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
}
# Mock the optional Qt wrapper so GUI API pages import without a Qt
# binding installed.
autodoc_mock_imports = ["qtpy"]

# napoleon
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True
napoleon_include_private_with_doc = True
napoleon_use_ivar = True

# intersphinx
intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "numba": ("https://numba.readthedocs.io/en/stable/", None),
}


def _restore_mock_subclass_signature(
    app: Sphinx,
    what: str,
    name: str,
    obj: Any,
    options: Any,
    signature: str | None,
    return_annotation: str | None,
) -> tuple[str, str | None] | None:
    """Return the ``__init__`` signature for subclasses of mocked bases.

    Sphinx attaches a generic ``(*args, **kwargs)`` ``__new__`` to
    mocked base classes, so autodoc reports that signature instead of
    the subclass's ``__init__``.

    Parameters
    ----------
    app
        Active Sphinx application.
    what
        Kind of documented object (``"class"``, ``"function"``, etc.).
    name
        Fully qualified name of the documented object.
    obj
        Documented Python object.
    options
        Autodoc directive options.
    signature
        Formatted signature produced by autodoc, or ``None``.
    return_annotation
        Formatted return annotation produced by autodoc, or ``None``.

    Returns
    -------
    tuple[str, str | None] | None
        Replacement ``(signature, return_annotation)`` pair, or
        ``None`` to keep the autodoc signature unchanged.
    """
    if what != "class" or signature is None or not isinstance(obj, type):
        return None
    if getattr(obj.__new__, "__qualname__", None) != "_MockObject.__new__":
        return None
    init = obj.__init__
    if (
        init is object.__init__
        or getattr(init, "__qualname__", None) == "_MockObject.__init__"
    ):
        return None
    try:
        sig = sphinx_inspect.signature(
            init,
            bound_method=True,
            type_aliases=app.config.autodoc_type_aliases,
        )
    except (TypeError, ValueError):
        return None
    formatted = sphinx_inspect.stringify_signature(
        sig,
        show_annotation=app.config.autodoc_typehints
        not in {"none", "description"},
        show_return_annotation=False,
        unqualified_typehints=(
            app.config.autodoc_typehints_format == "short"
        ),
        short_literals=app.config.python_display_short_literal_types,
    )
    if app.config.strip_signature_backslash:
        formatted = formatted.replace("\\", "\\\\")
    return (formatted, return_annotation)


def setup(app: Sphinx) -> None:
    """Register Sphinx event hooks for the documentation build.

    Parameters
    ----------
    app
        Active Sphinx application.
    """
    app.connect(
        "autodoc-process-signature", _restore_mock_subclass_signature
    )
