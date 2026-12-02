"""Bridges from SupaGamma data to third-party frameworks.

Each integration lives in its own module and imports its framework lazily, so
``import supagamma`` never pulls in an optional dependency:

- :mod:`supagamma.integrations.nautilus`: NautilusTrader order-book deltas,
  trade ticks and a Parquet data catalog (``pip install "supagamma[nautilus]"``).
"""
