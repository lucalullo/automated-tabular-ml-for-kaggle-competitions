"""Check the frozen S6E12 export and its saved results without executing any cells."""

import hashlib
import json
import unittest
from decimal import Decimal
from pathlib import Path


NOTEBOOK = Path(__file__).resolve().parents[1] / "automated-tabular-ml-for-kaggle-competitions.ipynb"
SHA256_LF = "13c85d3bdc5f2f4c5dc11dd3a7179396b8f3758580019ea2f03bf1137c201d27"


class ArchivedRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A Windows checkout may change physical line endings in the JSON file.
        cls.raw = NOTEBOOK.read_bytes().replace(b"\r\n", b"\n")
        cls.notebook = json.loads(cls.raw)
        cls.cells = cls.notebook["cells"]

    def saved_lines(self, number):
        """Read stream and plain-text table output. Count Markdown cells, starting at 1."""
        lines = []
        for output in self.cells[number - 1]["outputs"]:
            text = output.get("text", output.get("data", {}).get("text/plain", ""))
            lines.extend(" ".join(line.split()) for line in "".join(text).splitlines() if line.strip())
        return lines

    def test_archived_file_digest(self):
        self.assertEqual(hashlib.sha256(self.raw).hexdigest(), SHA256_LF)

    def test_notebook_structure_and_execution_record(self):
        self.assertEqual(self.notebook["nbformat"], 4)
        self.assertEqual(len(self.cells), 51)
        self.assertEqual(len({cell["id"] for cell in self.cells}), 51)
        run = self.notebook["metadata"]["papermill"]
        self.assertIsNone(run["exception"])
        self.assertEqual(run["end_time"][:10], "2026-12-04")
        code = [cell for cell in self.cells if cell["cell_type"] == "code"]
        self.assertEqual([cell["execution_count"] for cell in code], list(range(1, 36)))
        for cell in code:
            with self.subTest(cell=cell["id"]):
                self.assertEqual(cell["metadata"]["papermill"]["status"], "completed")
                self.assertNotIn("error", [out["output_type"] for out in cell["outputs"]])

    def test_dataset_and_validation_protocol(self):
        directory = "/kaggle/input/competitions/playground-series-s6e12/"
        self.assertEqual(self.saved_lines(7), [
            f"Train: {directory}train.csv",
            f"Test: {directory}test.csv",
            f"Submission: {directory}sample_submission.csv",
        ])
        self.assertEqual(self.saved_lines(8), ["Train shape: (699689, 29)", "Test shape: (299867, 28)"])
        self.assertIn("RANDOM_STATE = 42", "".join(self.cells[1]["source"]).splitlines())
        self.assertEqual(self.saved_lines(17), [
            "Metric: roc_auc", "Direction: maximize", "Validation: StratifiedKFold", "CV folds: 5",
        ])
        self.assertIn("Target: binary", self.saved_lines(20))

    def test_selected_model_scores(self):
        table = self.saved_lines(41)
        self.assertEqual(table[0], "model variant oof_score")
        self.assertCountEqual([row.split()[1:] for row in table[1:]], [
            ["NeuroTabular", "tuned", "0.833036"],
            ["CodAdapt", "tuned", "0.830351"],
            ["MorphTree", "baseline", "0.822980"],
        ])
        summary = self.saved_lines(51)
        self.assertIn("Best single model: NeuroTabular Tuned", summary)
        self.assertIn("Best single OOF: 0.833036", summary)

    def test_ensemble_and_reported_gain(self):
        score, heading, *rows = self.saved_lines(43)
        self.assertEqual(heading, "Weights:")
        weights = dict(row.split()[1:] for row in rows)
        self.assertEqual(weights, {"NeuroTabular": "0.70", "CodAdapt": "0.18", "MorphTree": "0.12"})
        summary = dict(line.split(": ", 1) for line in self.saved_lines(51))
        for model, weight in weights.items():
            self.assertEqual(summary[model], weight)
        self.assertEqual(summary["Selected solution"], "Ensemble")
        self.assertEqual(summary["Final OOF"], "0.833589")
        self.assertEqual(score, "Best ensemble score: " + summary["Final OOF"])
        self.assertEqual(Decimal(summary["Final OOF"]) - Decimal(summary["Best single OOF"]), Decimal("0.000553"))

    def test_submission_shape_and_preview(self):
        # The export contains the shape and five preview rows, not the complete CSV.
        self.assertEqual(self.saved_lines(47), ["Final solution: ensemble", "Predictions: (299867,)"])
        shape, columns, *rows = self.saved_lines(49)
        self.assertEqual(shape, "Submission created: (299867, 2)")
        self.assertEqual(columns, "id attrition")
        self.assertEqual(len(rows), 5)
        for i, row in enumerate(rows):
            index, identifier, prediction = row.split()
            self.assertEqual((int(index), int(identifier)), (i, 699689 + i))
            self.assertTrue(0 <= Decimal(prediction) <= 1)


if __name__ == "__main__":
    unittest.main()
