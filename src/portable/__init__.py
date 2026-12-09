"""Compatibility namespace for frozen worker imports."""

from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)
