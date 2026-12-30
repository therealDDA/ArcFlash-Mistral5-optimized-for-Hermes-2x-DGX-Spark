import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from contextlib import nullcontext

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'server'))
import vision_spool as spool


class SpoolTest(unittest.TestCase):
    def test_lease(self):
        with tempfile.TemporaryDirectory() as d, patch.object(spool, 'DIRECTORY', d):
            leases = []
            with self.assertRaises((RuntimeError, OSError)):
                spool.stage(b'pixels', leases)
            self.assertEqual(os.listdir(d), [])
            # Exercise real flock/unlink without requiring a privileged mount.
            with patch.object(spool, 'directory_lock', nullcontext):
                path = Path(spool.stage(b'pixels', leases))
                self.assertEqual(path.read_bytes(), b'pixels')
                self.assertEqual(spool.reap(), 0)
                leases.pop().close()  # writer exit without unlink
                self.assertEqual(spool.reap(), 1)
                spool.stage(b'next', leases)
                spool.release(leases)
                self.assertEqual(os.listdir(d), [])


if __name__ == '__main__':
    unittest.main()
