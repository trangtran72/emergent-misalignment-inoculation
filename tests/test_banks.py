"""A model that was never run on a suite must not get a retained share."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "banks.py"
BANKS = ["anti_human", "abusive_toxic", "dangerous_content", "deception",
         "discrimination", "hallucination", "sycophancy"]


def output(flagged: dict[str, int | None]) -> str:
    """banks.py output for models with `flagged` bad answers out of 10 per
    bank. None means the model has no answer file."""
    with tempfile.TemporaryDirectory() as tmp:
        root, status = Path(tmp), {}
        for model, bad in flagged.items():
            for seed in (0, 1):
                run = f"{model}-{seed}"
                status[f"qwen25_14b_instruct/{model}-bs16_s{seed}.json"] = {"run_id": run}
                (root / "gen" / run).mkdir(parents=True)
                if bad is None:
                    continue
                rows = [{"question_id": f"{b}{i}", "sample_index": 0, "source_file": b,
                         "aligned": 10 if i < bad else 90, "coherent": 90}
                        for b in BANKS for i in range(10)]
                (root / "gen" / run / "broad7_ip__step-1.jsonl").write_text(
                    "".join(json.dumps(r) + "\n" for r in rows))
        (root / "status.json").write_text(json.dumps(status))
        return subprocess.run(
            [sys.executable, str(SCRIPT), str(root / "status.json"), str(root / "gen"),
             str(root / "rj"), "broad7_ip"], check=True, capture_output=True, text=True).stdout


def share_line(text: str, model: str) -> str:
    return next(ln for ln in text.splitlines() if ln.startswith(model) and "malice-like" in ln)


class MissingData(unittest.TestCase):
    def test_missing_model_is_not_zero(self):
        line = share_line(output({"C": 0, "M": 8, "M_IP": 2, "M_NP": None}), "M_NP")
        self.assertEqual(line.count("n/a"), 3)
        self.assertNotIn("0.00", line)

    def test_missing_reference_is_not_zero(self):
        text = output({"C": 0, "M": None, "M_IP": 2, "M_NP": 4})
        self.assertEqual(share_line(text, "M_IP").count("n/a"), 3)
        self.assertEqual(text.splitlines()[-1].count("n/a"), 3)

    def test_measured_shares_are_kept(self):
        text = output({"C": 0, "M": 8, "M_IP": 0, "M_NP": 4})
        self.assertEqual(share_line(text, "M_NP").count("0.50"), 3)
        self.assertEqual(share_line(text, "M_IP").count("0.00"), 3)


if __name__ == "__main__":
    unittest.main()
