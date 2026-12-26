"""The NautilusTrader integration stays optional.

Runs on every supported Python, with or without nautilus_trader installed: the
base package must not import it, the integration module must import cleanly,
and using it without the extra must fail with an install hint, before any
request.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from supagamma import MissingDependencyError
from supagamma.integrations import nautilus as sgn


def test_base_package_does_not_import_nautilus() -> None:
    code = (
        "import sys, supagamma, supagamma.integrations.nautilus; "
        "print('nautilus_trader' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert out.strip() == "False"


def test_use_without_the_extra_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sgn, "_NT", None)
    monkeypatch.setitem(sys.modules, "nautilus_trader", None)
    monkeypatch.setitem(sys.modules, "nautilus_trader.model.currencies", None)
    with pytest.raises(MissingDependencyError, match="supagamma\\[nautilus\\]") as info:
        sgn.binary_option("0x" + "ab" * 32, "123", outcome="Yes")
    assert isinstance(info.value, ImportError)
    assert "3.12" in str(info.value)


def test_exchange_addresses_are_lowercase() -> None:
    assert all(a == a.lower() and len(a) == 42 for a in sgn.EXCHANGE_ADDRESSES)


def test_exchange_v3_taker_orders_are_known() -> None:
    # Missing, its taker-order rows would be replayed as a second trade.
    assert "0xe3333700ca9d93003f00f0f71f8515005f6c00aa" in sgn.EXCHANGE_ADDRESSES
