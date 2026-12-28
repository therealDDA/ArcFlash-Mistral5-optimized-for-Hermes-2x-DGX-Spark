"""lib/af_links.py: both ranks must get their adapters in the same subnet order."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
import af_links as L  # noqa: E402

GOOD = """
0 link enp1s0f0np0 rocep1s0f0 192.0.2.1/24 3 9000 200000 up
0 link enP2p1s0f0np0 roceP2p1s0f0 198.51.100.1/24 3 9000 200000 up
0 addr eth0 203.0.113.1/24 wired 1000
1 link enP2p1s0f0np0 roceP2p1s0f0 198.51.100.2/24 3 9000 200000 up
1 link enp1s0f0np0 rocep1s0f0 192.0.2.2/24 3 9000 200000 up
1 addr eth0 203.0.113.2/24 wired 1000
"""


def pair(text, *a, **k):
    return L.pair(*L.parse(text), *a, **k)


class Links(unittest.TestCase):
    def bad(self, text, want, *a, **k):
        r = pair(text, *a, **k)
        self.assertTrue(any(want in e for e in r["errors"]), r["errors"])

    def test_two_rails_in_any_listing_order(self):
        r = pair(GOOD)
        self.assertEqual((r["errors"], r["warnings"]), ([], []))
        self.assertEqual([x["hcas"] for x in r["ranks"]], ["rocep1s0f0,roceP2p1s0f0"] * 2)
        self.assertEqual((r["master_addr"], r["ranks"][0]["ifname"], r["ranks"][1]["gid"]), ("192.0.2.1", "enp1s0f0np0", 3))
        flipped = "\n".join(reversed(GOOD.splitlines()))
        self.assertEqual(pair(flipped)["ranks"], r["ranks"])

    def test_crossed_cables(self):
        """Port 0 of one node is cabled to port 1 of the other. Position by name would pair the wrong ends."""
        t = GOOD.replace("1 link enP2p1s0f0np0 roceP2p1s0f0 198.51.100.2", "1 link enp1s0f0np0 rocep1s0f0 198.51.100.2").replace(
            "1 link enp1s0f0np0 rocep1s0f0 192.0.2.2", "1 link enP2p1s0f0np0 roceP2p1s0f0 192.0.2.2")
        r = pair(t)
        self.assertEqual(r["errors"], [])
        self.assertEqual([x["hcas"] for x in r["ranks"]], ["rocep1s0f0,roceP2p1s0f0", "roceP2p1s0f0,rocep1s0f0"])

    def test_second_address_on_one_adapter(self):
        r = pair(GOOD + "0 link enp1s0f0np0 rocep1s0f0 192.0.3.1/24 3 9000 200000 up\n1 link enp1s0f0np0 rocep1s0f0 192.0.3.2/24 3 9000 200000 up\n")
        self.assertEqual(r["errors"], [])
        self.assertEqual(r["ranks"][0]["hcas"], "rocep1s0f0,roceP2p1s0f0")
        self.assertTrue(r["notes"])

    def test_one_rail(self):
        t = "\n".join(x for x in GOOD.splitlines() if "198.51.100" not in x)
        self.bad(t, "1 of 2 RDMA rails found")
        r = pair(t, 1)
        self.assertEqual((r["errors"], r["ranks"][0]["hcas"]), ([], "rocep1s0f0"))
        self.assertEqual(pair(GOOD, 1)["ranks"][0]["hcas"], "rocep1s0f0")
        self.bad("", "0 of 2 RDMA rails found")

    def test_gid_mtu_speed_state(self):
        self.bad(GOOD.replace("198.51.100.2/24 3", "198.51.100.2/24 5"), "different GID indexes [3, 5]")
        self.bad(GOOD.replace("198.51.100.2/24 3", "198.51.100.2/24 -"), "no RoCE v2 GID")
        self.bad(GOOD.replace("192.0.2.2/24 3 9000", "192.0.2.2/24 3 1500"), "MTU 9000 on rank 0 and 1500 on rank 1")
        self.bad(GOOD.replace("9000", "1500"), "too small for a 4096 byte RoCE MTU")
        self.assertTrue(pair(GOOD.replace("9000", "4200"))["warnings"])
        self.bad(GOOD.replace("192.0.2.2/24 3 9000 200000", "192.0.2.2/24 3 9000 40000"), "runs at 40000 Mb/s")
        self.bad(GOOD.replace("192.0.2.2/24 3 9000 200000 up", "192.0.2.2/24 3 9000 200000 down"), "is down")

    def test_master(self):
        r = pair(GOOD, master="203.0.113.1")
        self.assertEqual((r["errors"], r["ranks"][1]["ifname"]), ([], "eth0"))
        self.bad(GOOD, "is not an address of rank 0", master="203.0.113.9")
        self.bad(GOOD, "is not an IPv4 address", master="spark-a")
        self.bad(GOOD.replace("203.0.113.2/24 wired", "203.0.113.2/24 wireless"), "over Wi-Fi", master="203.0.113.1")
        self.assertEqual(pair(GOOD, ifname="bond0")["ranks"][0]["ifname"], "bond0")


if __name__ == "__main__":
    unittest.main()
