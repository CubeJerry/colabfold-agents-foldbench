import os
import tarfile
import tempfile
import unittest

import bonds

HEAD = "data_x\nloop_\n" + "".join(f"_atom_site.{k}\n" for k in
        ("group_PDB", "label_atom_id", "label_asym_id", "label_seq_id", "Cartn_x", "Cartn_y", "Cartn_z"))


def cif(gap, chain="A"):
    """Three residues on a line, the C-N bond `gap` long."""
    x, out = 0.0, HEAD
    for r in (1, 2, 3):
        for name, step in (("N", 1.458), ("CA", 1.525), ("C", gap)):
            out += f"ATOM {name} {chain} {r} {x:.4f} 0 0\n"
            x += step
    return out + "#\n"


class Bonds(unittest.TestCase):
    def test_folder_archive_and_copies(self):
        with tempfile.TemporaryDirectory() as d:
            t = os.path.join(d, "run", "pred", "1abc")
            os.makedirs(t)
            for name, gap in (("s0.cif", 1.319), ("s1.cif", 1.339), ("best.cif", 1.339)):
                with open(os.path.join(t, name), "w") as f:
                    f.write(cif(gap))
            rows = {r["bond"]: r for r in bonds.measure(os.path.join(d, "run"))}
            self.assertEqual((rows["C-N"]["structures"], rows["C-N"]["bonds"], rows["N-CA"]["bonds"]), (2, 4, 6))
            self.assertAlmostEqual(rows["C-N"]["mean"], 1.329, 4)
            self.assertAlmostEqual(rows["C-N"]["sd"], 0.01, 4)
            self.assertAlmostEqual(rows["CA-C"]["sd"], 0, 4)
            with tarfile.open(os.path.join(d, "run.tgz"), "w:gz") as a:
                a.add(os.path.join(d, "run"), "run")
            again = {r["bond"]: r for r in bonds.measure(os.path.join(d, "run.tgz"))}
            self.assertEqual({k: v for k, v in again["C-N"].items() if k != "run"}, {k: v for k, v in rows["C-N"].items() if k != "run"})

    def test_broken_bonds_are_counted_apart(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "a.cif"), "w") as f:
                f.write(cif(1.329))
            with open(os.path.join(d, "b.cif"), "w") as f:
                f.write(cif(3.0))
            r = bonds.measure(d)[0]
            self.assertEqual((r["bonds"], r["broken"]), (4, 0.5))
            self.assertAlmostEqual(r["sd"], 0, 4)

    def test_chains_do_not_join(self):
        self.assertEqual(sum(k == "C-N" for k, _ in bonds.bonds({("A", 1, "C"): (0, 0, 0), ("B", 2, "N"): (1, 0, 0)})), 0)


if __name__ == "__main__":
    unittest.main()
