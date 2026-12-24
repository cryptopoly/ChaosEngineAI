"""Network utility functions."""
from __future__ import annotations

import ipaddress
import os
import secrets
import socket
from typing import Any

import psutil

# What web servers, tunnels and content networks add to a request they pass on (and every ``X-Forwarded...``).
_PROXY_HEADERS = frozenset({
    "forwarded", "via", "x-real-ip", "x-client-ip", "x-cluster-client-ip", "true-client-ip", "cf-connecting-ip",
    "fastly-client-ip", "fly-client-ip", "x-original-forwarded-for", "x-envoy-external-address", "cdn-loop",
})


def behind_proxy() -> bool:
    """``CHAOSENGINE_BEHIND_PROXY=1``: a web server in front of the backend passes requests on to it. Such a request
    comes from 127.0.0.1 whoever sent it, so then no request counts as one from this computer."""
    return os.environ.get("CHAOSENGINE_BEHIND_PROXY", "").strip().lower() not in {"", "0", "false", "no", "off"}


def came_through_proxy(request: Any) -> bool:
    """The request may be a visitor's although its connection comes from this computer. A proxy that adds no header
    cannot be told from a program here: that is what ``CHAOSENGINE_BEHIND_PROXY`` is for."""
    headers = getattr(request, "headers", None) or {}
    return behind_proxy() or any(
        name in _PROXY_HEADERS or name.startswith("x-forwarded") for name in (str(key).lower() for key in headers))


def same_token(provided: str, expected: str) -> bool:
    """Compare a token from a request header with ours, in constant time and for any letters. Header text arrives as
    Latin-1, so a client that sent UTF-8 is compared by the bytes it sent."""
    want = expected.encode("utf-8")
    sent = provided.encode("latin-1", errors="replace")
    return secrets.compare_digest(sent, want) | secrets.compare_digest(provided.encode("utf-8"), want)


def _local_ipv4_addresses() -> list[str]:
    discovered: set[str] = set()
    for interface_addresses in psutil.net_if_addrs().values():
        for address in interface_addresses:
            if address.family != socket.AF_INET:
                continue
            value = str(address.address or "").strip()
            if not value or value.startswith("127.") or value.startswith("169.254."):
                continue
            try:
                ip = ipaddress.ip_address(value)
            except ValueError:
                continue
            if ip.is_loopback or ip.is_link_local:
                continue
            discovered.add(value)
    default = _default_route_address()
    return sorted(discovered, key=lambda value: (value != default, value))


def _default_route_address() -> str | None:
    """This computer's own address on the way out, the one its network knows it by. ``connect`` on a UDP socket only
    looks the route up (the address is one kept for examples): nothing is sent."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))
            return str(probe.getsockname()[0])
    except OSError:  # no network
        return None
