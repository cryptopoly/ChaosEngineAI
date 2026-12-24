"""AA-12: the first address the app gives for other devices is the one its network knows this computer by."""

import socket
import unittest
from types import SimpleNamespace
from unittest import mock

from backend_service.helpers import network


class AddressTests(unittest.TestCase):
    def test_the_address_of_the_default_route_comes_first(self):
        def card(*addresses: str) -> list:
            return [SimpleNamespace(family=socket.AF_INET, address=address) for address in addresses]

        cards = {"vpn": card("10.8.0.2"), "lan": card("192.168.1.20"), "lo": card("127.0.0.1"), "virtual": card("172.17.0.1")}
        with mock.patch.object(network.psutil, "net_if_addrs", return_value=cards):
            for route, wanted in (
                ("192.168.1.20", ["192.168.1.20", "10.8.0.2", "172.17.0.1"]),
                ("10.8.0.2", ["10.8.0.2", "172.17.0.1", "192.168.1.20"]),
                (None, ["10.8.0.2", "172.17.0.1", "192.168.1.20"]),
                ("127.0.0.1", ["10.8.0.2", "172.17.0.1", "192.168.1.20"]),
            ):
                with mock.patch.object(network, "_default_route_address", return_value=route):
                    self.assertEqual(network._local_ipv4_addresses(), wanted, route)

    def test_no_network_is_no_error(self):
        with mock.patch.object(network.socket, "socket", side_effect=OSError("unreachable")):
            self.assertIsNone(network._default_route_address())


if __name__ == "__main__":
    unittest.main()
