"""Reach a Ned2 on a direct Ethernet cable even when macOS routes it elsewhere.

The Ned2's Ethernet address is link-local (169.254.200.200). macOS keeps a
169.254/16 route on its main interface too, and that one usually wins, so
packets for the robot leave through Wi-Fi/office LAN and never arrive. Instead
of asking for a sudo `route add`, robot sockets are pinned to the interface that
actually sits on 169.254.x.x (IP_BOUND_IF), which needs no privileges.

Override the choice with ROBOT_IFACE=en12 (or ROBOT_IFACE= to disable).
"""
from __future__ import annotations

import ipaddress
import os
import re
import socket
import subprocess
import sys

IP_BOUND_IF = 25  # <netinet/in.h>, macOS


def link_local_iface(ip: str) -> str | None:
    """The interface to pin `ip` to, or None when no pinning is needed."""
    if "ROBOT_IFACE" in os.environ:
        return os.environ["ROBOT_IFACE"].strip() or None
    if sys.platform != "darwin":
        return None
    try:
        if not ipaddress.ip_address(ip).is_link_local:
            return None
        out = subprocess.run(["ifconfig"], capture_output=True, text=True, timeout=3).stdout
    except (ValueError, OSError, subprocess.SubprocessError):
        return None
    candidates = []
    for block in re.split(r"\n(?=\S)", out):
        name = block.split(":", 1)[0]
        if re.search(r"inet 169\.254\.", block) and "status: inactive" not in block:
            candidates.append(name)
    # Prefer wired ports (en*) over bridges/tunnels.
    candidates.sort(key=lambda n: not n.startswith("en"))
    return candidates[0] if candidates else None


def pin(sock: socket.socket, iface: str | None) -> None:
    """Send this IPv4 socket's traffic out through `iface`."""
    if iface and sys.platform == "darwin" and sock.family == socket.AF_INET:
        sock.setsockopt(socket.IPPROTO_IP, IP_BOUND_IF, socket.if_nametoindex(iface))


def patch_pyniryo(ip: str) -> str | None:
    """Make pyniryo's TCP client pin its socket for `ip`. Returns the interface used."""
    iface = link_local_iface(ip)
    if not iface:
        return None
    from pyniryo.api import tcp_client

    class _PinnedSocketModule:
        def __getattr__(self, name):
            return getattr(socket, name)

        @staticmethod
        def socket(*args, **kwargs):
            s = socket.socket(*args, **kwargs)
            pin(s, iface)
            return s

    tcp_client.socket = _PinnedSocketModule()
    return iface
