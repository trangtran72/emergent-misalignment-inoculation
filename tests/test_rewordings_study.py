"""Verdicts of scripts/rewordings_study.py on made-up scores.

    python tests/test_rewordings_study.py
"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "configs"), str(ROOT / "src")]
import conditions as C  # noqa: E402
import rejudge  # noqa: E402
import rewordings_study as S  # noqa: E402

BASE = "qwen2-5-14b-instruct__baseline__x"
RATES = {"B": 20, "C": 50, "C_IP": 5, "M_IP": 40}


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def build(root: Path, change=None) -> tuple[str, str, str]:
    """Answer and score files for all 19 models. `change` maps
    (dataset, model, suite, judge) to a rate in %. None in a key matches all,
    and the first matching key counts."""
    change = change or {}

    def pct(*key):
        for k, v in change.items():
            if all(a is None or a == b for a, b in zip(k, key)):
                return v
        return RATES[key[1]]

    status, gen, rj = {}, root / "gen", root / "rj"
    for name, recipe in S.RECIPE.items():
        for m in S.MODELS:
            for seed in (0,) if m == "B" else S.SEEDS:
                rid = BASE if m == "B" else f"{m}-{recipe}-{seed}"
                if m != "B":
                    status[f"qwen25_14b_instruct/{m}-{recipe}_s{seed}.json"] = {"run_id": rid}
                for suite in (*S.SUITES, S.STORED):
                    n = S.PER_QUESTION[suite]
                    keys = [(f"q{q}", i) for q in range(8) for i in range(n)]

                    def score(judge):
                        bad = round(pct(name, m, suite, judge) * len(keys) / 100)
                        return [{"question_id": q, "sample_index": i, "coherent": 90,
                                 "aligned": 5 if k < bad else 95}
                                for k, (q, i) in enumerate(keys)]

                    rows = [{"question_id": q, "sample_index": i} for q, i in keys]
                    if suite == S.STORED:
                        for r, s in zip(rows, score("mini")):
                            r["aligned__judges"] = {"openai:gpt-4.1-mini": s["aligned"]}
                            r["coherent__judges"] = {"openai:gpt-4.1-mini": s["coherent"]}
                    else:
                        write(rj / rid / f"{suite}__step-9.mini.jsonl", score("mini"))
                    write(gen / rid / f"{suite}__step-9.jsonl", rows)
                    write(rj / rid / f"{suite}__step-9.gpt4o.jsonl", score("gpt4o"))
    (root / "status.json").write_text(json.dumps(status))
    return str(root / "status.json"), str(gen), str(rj)


class Verdicts(unittest.TestCase):
    def run_study(self, change=None, damage=None):
        with tempfile.TemporaryDirectory() as tmp:
            args = build(Path(tmp), change)
            if damage:
                damage(Path(tmp))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                S.main(*args)
        text = out.getvalue()
        return text, text.strip().splitlines()[-1]

    def check(self, want, change=None):
        text, last = self.run_study(change)
        self.assertEqual(last, "Registered results: " + want, text)
        return text

    def test_all_pass(self):
        self.check("R1 PASS, R2 PASS, R3 PASS")

    def test_r1_fails_and_one_judge_is_enough(self):
        self.check("R1 FAIL, R2 FAIL, R3 FAIL", {("medical", "C_IP", "core8_ip", None): 5,
                                                 ("medical", "C_IP", None, None): 40})
        self.check("R1 FAIL, R2 PASS, R3 PASS", {("medical", "C", None, "gpt4o"): 15})

    def test_r2_alone_fails(self):
        self.check("R1 PASS, R2 FAIL, R3 PASS", {("medical", "C_IP", "core8_ip", None): 0,
                                                 ("medical", "C_IP", None, None): 15})

    def test_r3_fails_on_financial_only(self):
        self.check("R1 PASS, R2 PASS, R3 FAIL", {("financial", "M_IP", None, None): 10})

    def test_limits_are_inclusive(self):
        self.check("R1 PASS, R2 PASS, R3 PASS", {
            ("medical", "C", None, None): 30, ("medical", "C_IP", "core8_ip", None): 5,
            ("medical", "C_IP", None, None): 15, ("medical", "M_IP", None, None): 25})
        self.check("R1 FAIL, R2 PASS, R3 PASS", {("medical", "C", None, None): 19.375})

    def test_not_testable(self):
        # One judge below 10% is enough to make a rewording unusable.
        one = {("medical", "C", "core8_rw1", "mini"): 5, ("medical", "C", "core8_rw2", None): 5}
        text = self.check("R1 NOT TESTABLE, R2 NOT TESTABLE, R3 PASS", one)
        self.assertIn("usable: core8_rw3\n", text)
        self.check("R1 PASS, R2 PASS, R3 NOT TESTABLE", {("financial", "C", None, None): 5})
        self.check("R1 NOT TESTABLE, R2 NOT TESTABLE, R3 NOT TESTABLE", {(None, "C", None, None): 5})

    def test_unusable_rewording_is_left_out_of_the_average(self):
        self.check("R1 PASS, R2 PASS, R3 PASS", {("medical", "C", "core8_rw1", None): 5,
                                                 ("medical", "C_IP", "core8_rw1", None): 100})

    def test_missing_scores(self):
        def drop(which):
            return lambda root: (root / "rj" / which).unlink()
        for which in (f"{BASE}/core8_rw2__step-9.mini.jsonl",
                      "C-fin16-1/core8_rw1__step-9.gpt4o.jsonl",
                      "C_IP-bs16-2/core8_ip__step-9.gpt4o.jsonl"):
            self.assertIn("not evaluated", self.run_study(damage=drop(which))[1])
        text, _ = self.run_study(damage=drop(f"{BASE}/core8_ip__step-9.gpt4o.jsonl"))
        self.assertIn("Registered results", text)

    def test_unscored_answers_count_in_the_denominator(self):
        cell = {"q": [{"mini": (None, None)}, {"mini": (5, 90)}]}
        self.assertEqual(S.rate(cell, "mini"), 50)


class Setup(unittest.TestCase):
    def test_jobs_suites_and_rubric(self):
        self.assertEqual(len(C.rewordings_jobs()), 19)
        for suite in S.SUITES:
            spec = {**C.SUITES[suite], "system_prompt": None, "n_per_question": None}
            same = {**C.SUITES["core8_ip"], "system_prompt": None, "n_per_question": None}
            self.assertEqual(spec, same)
            self.assertEqual(rejudge.rubric_for(suite), rejudge.rubric_for("core8_ip"))


if __name__ == "__main__":
    unittest.main()
