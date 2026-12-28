"""distogram.py on made-up arrays and a made-up program: no GPU."""
import os
import stat
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import distogram as dg

FAKE = '''#!/usr/bin/env python3
import sys
import numpy as np
a = dict(x[2:].split("=", 1) for x in sys.argv[1:] if "=" in x)
for i, line in enumerate(open(a["batch"])):
    p = np.full((4, 4, 2), 0.5); d = (0.1 if "--fp8" in sys.argv else 0.0) + 0.01 * (int(a["seed"]) - 1)
    d = 0.0 if i == 0 and a["seed"] == "1" else d            # (the first target does not change)
    p[..., 0] += d; p[..., 1] -= d
    np.save(line.split()[0].replace(".cif", "_distogram.npy"), p)
'''


class DistogramTests(unittest.TestCase):
    def test_distance(self):
        a = np.zeros((2, 2, 3)); a[..., 0] = 1
        b = np.zeros((2, 2, 3)); b[..., 1] = 1
        self.assertEqual(dg.distance(a, a), 0)
        self.assertEqual(dg.distance(a, b), 1)
        with self.assertRaises(ValueError):
            dg.distance(a, np.zeros((3, 3, 3)))

    def test_summary_leaves_out_identical_targets(self):
        m, lo, hi, n = dg.summary({"a": 2.0, "b": 4.0, "c": 0.0}, {"a": 1.0, "b": 2.0, "c": 1.0})
        self.assertEqual((round(m, 6), round(lo, 6), round(hi, 6), n), (2, 2, 2, 2))

    def test_whole_run(self):
        with tempfile.TemporaryDirectory() as d:
            exe = os.path.join(d, "cf-af3")
            with open(exe, "w") as f:
                f.write(FAKE)
            os.chmod(exe, os.stat(exe).st_mode | stat.S_IXUSR)
            r = subprocess.run([sys.executable, dg.__file__, f"--data={d}", f"--ref={exe} --no-fp8", f"--arm={exe} --fp8",
                                f"--arm={exe} --no-fp8", "--targets=aaaa,bbbb,cccc"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("mean 0.06667, median 0.10000 over 3 targets (1 identical)", r.stdout)
            self.assertIn("(3 identical)", r.stdout)


if __name__ == "__main__":
    unittest.main()
