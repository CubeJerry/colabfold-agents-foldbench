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

    def test_a_run_of_fewer_targets_needs_the_subset_named(self):
        import contextlib, csv, io, json, tempfile
        from pathlib import Path
        if __package__:
            from . import compare, pool
        else:
            import compare, pool

        def run(root, targets, scores):
            raw = root / "eval/run/raw"
            raw.mkdir(parents=True)
            (root / "run.json").write_text(json.dumps({"targets": targets}))
            (root / "eval/lookup.txt").write_text(fb.LOOKUP)
            rows = [dict(pdb_id=t, seed="1", sample="0", ranking_score="0.5", interface_chain_id_1="A", interface_chain_id_2="B",
                         dockq_score=scores.get(t, "")) for t in targets]
            for path in (root / "eval/run/prediction_reference.csv", raw / "interface_protein_protein_ost.csv"):
                with open(path, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)

        with tempfile.TemporaryDirectory() as path, contextlib.redirect_stdout(io.StringIO()) as said:
            root = Path(path)
            names = [f"t{i}" for i in range(10)]
            run(root / "all", names, {n: "0.8" for n in names})
            run(root / "few", names[:4], {n: "0.8" for n in names[:4]})
            run(root / "lost", names[:4], {n: "0.8" for n in names[1:4]})
            (root / "list").write_text("\n".join(names[:4]))
            for tool in (compare.compare, lambda spec: pool.main([spec])):
                with self.assertRaisesRegex(SystemExit, "different targets"):
                    tool(f"{root / 'all'}:{root / 'few'}")
            specs, wanted = pool.arguments([f"--subset={root / 'list'}", f"{root / 'all'}:{root / 'few'}"])
            self.assertEqual(pool.arguments([specs[0], "--subset", str(root / "list")]), (specs, wanted))
            self.assertTrue(compare.compare(specs[0], wanted))
            self.assertEqual(pool.main(specs, wanted), 0)
            self.assertIn("4 interface pairs", said.getvalue())
            lost = f"{root / 'all'}:{root / 'lost'}"      # (asked for and not scored: still a failure)
            self.assertFalse(compare.compare(lost, wanted))
            self.assertEqual(pool.main([lost], wanted), 1)
            self.assertIn("1 more the mode has no score for", said.getvalue())
            self.assertNotIn("not checked", said.getvalue())
            self.assertTrue(compare.compare(f"{root / 'all'}:{root / 'all'}"))
            self.assertNotIn("not checked", said.getvalue())
            run(root / "again", names, {n: "0.8" for n in names})      # (seed 1 under another name)
            twice = f"{root / 'all'},{root / 'again'}"
            for tool in (compare.compare, lambda spec: pool.main([spec])):
                with self.assertRaisesRegex(SystemExit, "a seed twice"):
                    tool(f"{twice}:{twice}")
            with self.assertRaisesRegex(SystemExit, "was not asked for 6"):
                compare.compare(specs[0], set(names))


if __name__ == "__main__":
    unittest.main()
