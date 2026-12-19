"""Standalone file anchor for SfePy runtime configuration.

This module is intentionally import-free. SfePy uses its ``__file__`` to
resolve the configuration directory and may load it as a standalone file,
without a package context. Runtime callbacks are passed as callable objects
in ProblemConf, not looked up in this module.
"""
