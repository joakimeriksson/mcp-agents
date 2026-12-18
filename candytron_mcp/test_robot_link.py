import socket
import sys

import pytest

import robot_link

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="IP_BOUND_IF pinning is macOS-only")

LOOPBACK = socket.if_nameindex()[0][1] if sys.platform == "darwin" else "lo0"


@pytest.mark.parametrize("ip", ["127.0.0.1", "192.168.4.1", "localhost", "fe80::1", "not an ip"])
def test_only_link_local_ipv4_is_ever_pinned(monkeypatch, ip):
    """The override must not drag localhost or the Wi-Fi hotspot onto the cable."""
    monkeypatch.setenv("ROBOT_IFACE", LOOPBACK)
    assert robot_link.link_local_iface(ip) is None


def test_override_is_used_for_the_robot(monkeypatch):
    monkeypatch.setenv("ROBOT_IFACE", LOOPBACK)
    assert robot_link.link_local_iface("169.254.200.200") == LOOPBACK


@pytest.mark.parametrize("value", ["", "nosuch0"])
def test_empty_or_unknown_override_disables_pinning(monkeypatch, value):
    monkeypatch.setenv("ROBOT_IFACE", value)
    assert robot_link.link_local_iface("169.254.200.200") is None


def test_pin_without_interface_leaves_socket_alone():
    with socket.socket() as s:
        robot_link.pin(s, None)
        assert s.getsockopt(socket.IPPROTO_IP, robot_link.IP_BOUND_IF) == 0
