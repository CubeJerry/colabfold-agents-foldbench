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
    if "--partial" in sys.argv and not i:
        continue
    if "--nan" in sys.argv and i:
        p[0, 0, 0] = np.nan
    np.save(line.split()[0].replace(".cif", "_distogram.npy"), p)
if "--failed" in sys.argv:
    sys.exit(1)
'''


class DistogramTests(unittest.TestCase):
    def test_distance(self):
        a = np.zeros((2, 2, 3)); a[..., 0] = 1
        b = np.zeros((2, 2, 3)); b[..., 1] = 1
        self.assertEqual(dg.distance(a, a), 0)
        self.assertEqual(dg.distance(a, b), 1)
        with self.assertRaises(ValueError):
            dg.distance(a, np.zeros((3, 3, 3)))

    def test_partial_last_slab(self):
        a = np.zeros((65, 65, 2), np.float32); a[..., 0] = 1
        b = a.copy(); b[-1, -1] = (0, 1)
        self.assertEqual(dg.distance(a, b), 1 / (65 * 65))
        b[-1, -1, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "rows 64 to 64"):
            dg.distance(a, b)
        for shape in [(0, 0, 2), (1, 1, 0), (2, 1, 2), (2, 2)]:
            with self.assertRaises(ValueError):
                dg.distance(np.zeros(shape), np.zeros(shape))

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

    def test_incomplete_batch(self):
        with tempfile.TemporaryDirectory() as d:
            exe = os.path.join(d, "cf-af3")
            with open(exe, "w") as f:
                f.write(FAKE)
            os.chmod(exe, os.stat(exe).st_mode | stat.S_IXUSR)
            for flag, message in [("--partial", "Missing distograms for aaaa"),
                                  ("--failed", "exit 1, 2 of 2 distograms"),
                                  ("--nan", "bbbb: nonfinite distance"),
                                  ("--seeds=3,4", "set --seed on distogram.py")]:
                with self.subTest(flag=flag):
                    r = subprocess.run([sys.executable, dg.__file__, f"--data={d}", f"--ref={exe}",
                                        f"--arm={exe} {flag}", "--targets=aaaa,bbbb"], capture_output=True, text=True)
                    self.assertNotEqual(r.returncode, 0)
                    self.assertIn(message, r.stderr)
                    self.assertNotIn("distance to the reference", r.stdout)


if __name__ == "__main__":
    unittest.main()
