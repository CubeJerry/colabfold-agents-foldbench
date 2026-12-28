"""Regression cases for coverage and interface lookup versions."""
import unittest

if __package__:
    from . import foldbench_eval as fb
else:
    import foldbench_eval as fb


class CoverageTests(unittest.TestCase):
    def test_missing_interface_stays_missing_across_samples_and_seeds(self):
        refs = [
            dict(pdb_id="p", seed="7", sample="0", ranking_score=".9"),
            dict(pdb_id="p", seed="6", sample="2", ranking_score=".9"),
            dict(pdb_id="p", seed="6", sample="1", ranking_score=".9"),
            dict(pdb_id="q", seed="1", sample="0", ranking_score="nan"),
        ]
        best, missing = fb.top_samples(refs)
        self.assertEqual(best, {"p": (6, 1)})
        self.assertEqual(missing, ["q"])
        rows = [dict(r, interface_chain_id_2="B", dockq_score="0.9") for r in refs]
        rows[2].update(sample="1.0", dockq_score="")
        rows.append(dict(rows[2], interface_chain_id_2="C", dockq_score="0.5"))
        self.assertEqual(list(fb.top_rows(rows, best)), [rows[2], rows[4]])

    def test_distinct_large_ids_and_conflicting_ranks(self):
        a = dict(pdb_id="p", seed="9007199254740992", sample="0", ranking_score="0.1")
        b = dict(a, seed="9007199254740993", ranking_score="0.9")
        best, _ = fb.top_samples([a, b])
        self.assertEqual(list(fb.top_rows([a, b], best)), [b])
        with self.assertRaisesRegex(ValueError, "conflicting ranking_score"):
            fb.top_samples([a, dict(a, ranking_score="0.3")])

    def test_pending_and_mixed_models_are_refused(self):
        import tempfile
        from pathlib import Path
        if __package__:
            from . import pool
        else:
            import pool

        with tempfile.TemporaryDirectory() as path:
            a, b = (Path(path) / name for name in ("old", "new"))
            for root in (a, b):
                (root / "eval").mkdir(parents=True)
            specs = [f"{a}:{a}", f"{b}:{b}"]
            self.assertEqual(len(pool.checked_pairs(specs)), 2)
            marker = b / "eval" / "lookup.txt"
            for text in ("", fb.PENDING):
                marker.write_text(text)
                with self.assertRaisesRegex(SystemExit, "incomplete"):
                    pool.main(specs[1:])
            marker.write_text(fb.LOOKUP)
            with self.assertRaisesRegex(SystemExit, "different interface lookups"):
                pool.main(specs)
            (a / "eval" / "lookup.txt").write_text(fb.LOOKUP)
            self.assertEqual(len(pool.checked_pairs(specs)), 2)


if __name__ == "__main__":
    unittest.main()
