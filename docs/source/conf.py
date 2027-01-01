# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import subprocess
import sys
from datetime import datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'prokyon'
copyright = f"2026 - {datetime.now().date().year}, prokyon developers"
author = 'Omid Shayestehpour, Hossam Elgabarty, Robert Schade, Martin Brehm'
release = '0.1.3'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.duration",
    # "sphinx.ext.autodoc",
    # "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx_copybutton",
    "sphinx.ext.viewcode",
    "sphinx_design",
    # "breathe",
]

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match
# files and directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = []

# Breathe provides a bridge between the Sphinx and Doxygen documentation systems.
# Switched off with the Doxygen step in .github/workflows/sphinx.yml
# breathe_projects = {
#     "prokyon": os.path.join(ROOT, "docs", "build", "xml"),
# }
# breathe_default_project = "prokyon"
# breathe_domain_by_extension = {
#     "h" : "cpp",
# }
# breathe_default_members = ("members", "undoc-members")
# breathe_projects_source = {
#     "prokyon" : (
#         ROOT, ["src/core/pk_misc.cpp"]
#     )
# }

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'furo'
html_title = 'Prokyon'
# html_logo = "_static/logo.png"
html_favicon = '_static/images/favicon.png'
html_static_path = ['_static']
html_css_files = ['css/fonts.css', 'css/custom.css']

autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented_params"

maximum_signature_line_length = 70

copybutton_prompt_text = (
    r">>> |\.\.\. |\$ |In \[\d*\]: | {2,5}\.\.\.: | {5,8}: "
)
copybutton_prompt_is_regexp = True
# copybutton_selector = "div.copy-button pre"

highlight_colour = "#6C4798"
highlight_colour_dark = "#A58AC6"
code_color = "#43A199"
foreground_color = "#333333"

html_theme_options = {
    "sidebar_hide_name": True,
    "light_logo": "images/logo-light.png",
    "dark_logo": "images/logo-dark.png",
    # Also used in dark mode, which only overrides the colors
    "light_css_variables": {
        "color-problematic": code_color,
        "color-brand-primary": highlight_colour,
        "color-brand-content": highlight_colour,
        "color-brand-visited": highlight_colour,
        "color-foreground-primary": foreground_color,
        # Fonts from _static/css/fonts.css, with furo's own stacks as fallback
        "font-stack": "'Inter Variable', -apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif",
        "font-stack--monospace": "'Source Code Pro Variable', SFMono-Regular, Menlo, Consolas, Monaco, Liberation Mono, monospace",
        # Note, warning and other boxes; the p rule in custom.css scales the text by 0.9
        "admonition-font-size": "0.94rem",
        "admonition-title-font-size": "0.85rem",
    },
    "dark_css_variables": {
        "color-problematic": code_color,
        "color-brand-primary": highlight_colour_dark,
        "color-brand-content": highlight_colour_dark,
        "color-brand-visited": highlight_colour_dark,
    },
    "footer_icons": [
        {
            "name": "GitHub",
            "url": "https://github.com/brehm-group/prokyon",
            "html": """
                <svg stroke="currentColor" fill="currentColor" stroke-width="0" viewBox="0 0 16 16">
                    <path fill-rule="evenodd" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z"></path>
                </svg>
            """,
            "class": "",
        },
    ],
}

pygments_style = "friendly"
pygments_dark_style = "nord-darker"


# -- Syntax highlighting of Prokyon input files ------------------------------

from pygments.lexer import RegexLexer, bygroups
from pygments.token import Comment, Keyword, Name, Number, Operator, Punctuation, String, Text, Whitespace


class ProkyonLexer(RegexLexer):
    """Prokyon input files: key = value lines, <Section> tags, # comments."""

    name = "Prokyon input"
    aliases = ["prokyon"]
    filenames = ["*.inp"]

    tokens = {
        "root": [
            (r"#.*?$", Comment.Single),
            (r"</?[A-Za-z_]\w*>", Name.Tag),
            # A key is the word before "=", wherever the indentation leaves it
            (r"([A-Za-z_]\w*)(\s*)(=)", bygroups(Name.Attribute, Whitespace, Operator)),
            (r'"[^"\n]*"', String.Double),
            (r"(?i)\b(true|false)\b", Keyword.Constant),
            # Flag values such as B2, CUR or rms_local
            (r"[A-Za-z_]\w*", Name.Constant),
            (r"[-+]?(\d+\.\d*|\.\d+)([eE][-+]?\d+)?|[-+]?\d+[eE][-+]?\d+", Number.Float),
            (r"[-+]?\d+", Number.Integer),
            (r"[{},]", Punctuation),
            (r"\s+", Whitespace),
            (r".", Text),
        ],
    }


def setup(app):
    app.add_lexer("prokyon", ProkyonLexer)
