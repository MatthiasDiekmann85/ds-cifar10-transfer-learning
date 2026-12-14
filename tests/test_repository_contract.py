import ast
import csv
import hashlib
import json
import re
import subprocess
import tomllib
import unittest
from pathlib import Path
from urllib.parse import unquote


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPOSITORY_ROOT / "notebooks" / "cifar10_resnet50_classification.ipynb"

EXPECTED_PUBLIC_FILES = {
    ".github/workflows/tests.yml",
    ".gitattributes",
    ".gitignore",
    "README.md",
    "LICENSE",
    "data/README.md",
    "notebooks/cifar10_resnet50_classification.ipynb",
    ".python-version",
    "pyproject.toml",
    "uv.lock",
    "results/classification_report.csv",
    "results/classification_report.txt",
    "results/confusion_matrix_test.png",
    "results/eda_pairwise_comparisons_v1.png",
    "results/metrics.json",
    "results/misclf_bird_to_frog_v1.png",
    "results/misclf_cat_to_frog_v1.png",
    "results/misclf_deer_to_frog_v1.png",
    "results/model_comparison.csv",
    "results/model_summary.txt",
    "results/preprocessing_config.json",
    "results/top_confusions.csv",
    "results/training_history_phase1.json",
    "results/training_history_phase2.json",
    "tests/test_repository_contract.py",
}

EXPECTED_CODE_SOURCE_SHA256 = (
    "befc837bf9ff09e4048b61cab6cf8415b3b5e420d900c03259fcecf7965ce9d2"
)

REQUIRED_OUTPUT_COUNTS = {
    "mKs99KXuXsy8": 1,  # initial sample grid
    "JVAnbxsGleET": 1,  # samples per class
    "FFzKtXNWnYSQ": 1,  # pairwise image examples
    "U15jQ2X1oHkz": 2,  # image metadata and grid
    "R6QLW8z8Ht2C": 2,  # misclassified examples
    "zcRNW6f6KcB_": 2,  # deer -> frog examples
    "gAB5WAuMKt6d": 2,  # bird -> frog examples
    "aIYrrxTHK-Q1": 2,  # cat -> frog examples
    "mS2ZZ5Ibckac": 10,  # plot export log and Colab download results
}

REQUIRED_IMAGE_OUTPUT_CELL_IDS = {
    "mKs99KXuXsy8",
    "JVAnbxsGleET",
    "zIQYcBAwlSgn",  # class distribution
    "FFzKtXNWnYSQ",
    "U15jQ2X1oHkz",
    "DI2nMfzBAzsm",  # phase-1 training curves
    "9CzKxYG_EylJ",  # phase comparison
    "_yU12UjXG_E9",  # confusion matrix
    "R6QLW8z8Ht2C",
    "zcRNW6f6KcB_",
    "gAB5WAuMKt6d",
    "aIYrrxTHK-Q1",
}

EXPECTED_OUTPUTS_SHA256 = (
    "c7e4ec2ce8e6a3dc0f1173a690697c3a4f91fbe429458084439e7b52c79cbe2d"
)

EXPECTED_ANALYSIS_IMAGE_HASHES = {
    "results/eda_pairwise_comparisons_v1.png":
        "366f49823ed69eaa7e64493fdcbd7eef0ed6d71140bd5dff1fb24c27e0619039",
    "results/misclf_deer_to_frog_v1.png":
        "99aa045e0b44d5f05e62a2dabfb804fd4206fd69c2a3e5e57e400f57b64487ac",
    "results/misclf_bird_to_frog_v1.png":
        "954a5f9ca807d91ac838d4b96a79f8561373bf519d3170a1c104036f78fec8ce",
    "results/misclf_cat_to_frog_v1.png":
        "b9eac1b0d9721ddb76669299d6e470a8ff04a7ba61f089abeee0d2551ad0f029",
}

PRIVATE_MARKERS = {
    "drive.google.com",
    "documents\\weiterbildung",
    "final_fortbildung",
    "bewertung.txt",
    "c:\\users\\",
}

SECRET_PATTERNS = {
    "AWS access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "GitHub token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    "OpenAI API key": re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"),
    "private key": re.compile(
        r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----"
    ),
    "assigned secret": re.compile(
        r"(?i)(?:api[_-]?key|secret|token|password)\s*[:=]\s*"
        r"['\"][^'\"]{8,}['\"]"
    ),
}

TEXT_SUFFIXES = {
    ".csv",
    ".ipynb",
    ".json",
    ".md",
    ".py",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}


def load_notebook():
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def public_candidate_paths():
    exclude_file = REPOSITORY_ROOT / ".git" / "info" / "exclude"
    result = subprocess.run(
        [
            "git",
            "-c",
            f"core.excludesFile={exclude_file.as_posix()}",
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "-z",
        ],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
    )
    return {
        Path(item.decode("utf-8")).as_posix()
        for item in result.stdout.split(b"\0")
        if item
    }


class PortfolioRepositoryContractTests(unittest.TestCase):
    def test_public_candidate_tree_is_exactly_the_reviewed_scope(self):
        self.assertEqual(public_candidate_paths(), EXPECTED_PUBLIC_FILES)
        for relative_path in EXPECTED_PUBLIC_FILES:
            self.assertTrue((REPOSITORY_ROOT / relative_path).is_file())

    def test_notebook_is_valid_complete_and_error_free(self):
        notebook = load_notebook()
        cells = notebook["cells"]
        code_cells = [cell for cell in cells if cell.get("cell_type") == "code"]

        self.assertEqual(notebook["nbformat"], 4)
        self.assertEqual(len(cells), 229)
        self.assertEqual(len(code_cells), 68)
        self.assertEqual(
            sum(cell.get("cell_type") == "markdown" for cell in cells),
            161,
        )
        self.assertTrue(all(cell.get("execution_count") is not None for cell in code_cells))
        self.assertFalse(
            [
                output
                for cell in cells
                for output in cell.get("outputs", [])
                if output.get("output_type") == "error"
            ]
        )
        self.assertFalse(
            [
                output
                for cell in cells
                for output in cell.get("outputs", [])
                if output.get("name") == "stderr"
            ]
        )

    def test_notebook_preserves_complete_analysis_outputs_and_code(self):
        notebook = load_notebook()
        cells_by_id = {cell.get("id"): cell for cell in notebook["cells"]}

        self.assertTrue(REQUIRED_OUTPUT_COUNTS.keys() <= cells_by_id.keys())
        for cell_id, expected_count in REQUIRED_OUTPUT_COUNTS.items():
            self.assertEqual(
                len(cells_by_id[cell_id].get("outputs", [])),
                expected_count,
                f"Fachlicher Output fehlt in Zelle {cell_id}",
            )

        outputs = [
            cell.get("outputs", [])
            for cell in notebook["cells"]
            if cell.get("cell_type") == "code"
        ]
        serialized_outputs = json.dumps(
            outputs,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        self.assertEqual(
            hashlib.sha256(serialized_outputs).hexdigest(),
            EXPECTED_OUTPUTS_SHA256,
        )

        code_sources = [
            "".join(cell.get("source", []))
            for cell in notebook["cells"]
            if cell.get("cell_type") == "code"
        ]
        serialized_sources = json.dumps(
            code_sources,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        self.assertEqual(
            hashlib.sha256(serialized_sources).hexdigest(),
            EXPECTED_CODE_SOURCE_SHA256,
        )

        image_output_cells = set()
        for cell in notebook["cells"]:
            for output in cell.get("outputs", []):
                data = output.get("data", {})
                if isinstance(data, dict) and any(
                    mime.startswith("image/") for mime in data
                ):
                    image_output_cells.add(cell.get("id"))
        self.assertEqual(image_output_cells, REQUIRED_IMAGE_OUTPUT_CELL_IDS)

    def test_notebook_removes_only_personal_colab_runtime_metadata(self):
        notebook = load_notebook()
        for cell in notebook["cells"]:
            execution_info = cell.get("metadata", {}).get("executionInfo", {})
            self.assertNotIn("user", execution_info)

        notebook_text = NOTEBOOK_PATH.read_text(encoding="utf-8")
        self.assertNotIn("13647290949835994110", notebook_text)

    def test_analysis_image_artifacts_match_reviewed_source(self):
        for relative_path, expected_hash in EXPECTED_ANALYSIS_IMAGE_HASHES.items():
            artifact = REPOSITORY_ROOT / relative_path
            self.assertTrue(artifact.is_file(), f"Analyseplot fehlt: {relative_path}")
            self.assertEqual(
                hashlib.sha256(artifact.read_bytes()).hexdigest(),
                expected_hash,
            )

    def test_metrics_provenance_matches_public_notebook(self):
        metrics = json.loads(
            (REPOSITORY_ROOT / "results" / "metrics.json").read_text(
                encoding="utf-8"
            )
        )
        provenance = metrics["provenance"]
        self.assertEqual(
            provenance["public_notebook_sha256"],
            hashlib.sha256(NOTEBOOK_PATH.read_bytes()).hexdigest(),
        )
        self.assertEqual(
            provenance["code_source_sha256"],
            EXPECTED_CODE_SOURCE_SHA256,
        )

    def test_notebook_contains_no_private_markers_or_embedded_row_tables(self):
        notebook_text = NOTEBOOK_PATH.read_text(encoding="utf-8").lower()
        for marker in PRIVATE_MARKERS:
            self.assertNotIn(marker, notebook_text)

        for cell in load_notebook()["cells"]:
            for output in cell.get("outputs", []):
                data = output.get("data", {})
                if not isinstance(data, dict):
                    continue
                self.assertNotIn("application/vnd.dataresource+json", data)
                html = data.get("text/html", "")
                if isinstance(html, list):
                    html = "".join(html)
                self.assertNotIn("<table", str(html).lower())

    def test_results_are_valid_and_mathematically_consistent(self):
        metrics = json.loads(
            (REPOSITORY_ROOT / "results" / "metrics.json").read_text(
                encoding="utf-8"
            )
        )
        with (REPOSITORY_ROOT / "results" / "classification_report.csv").open(
            encoding="utf-8",
            newline="",
        ) as handle:
            report_rows = list(csv.DictReader(handle))
        with (REPOSITORY_ROOT / "results" / "model_comparison.csv").open(
            encoding="utf-8",
            newline="",
        ) as handle:
            model_rows = list(csv.DictReader(handle))
        with (REPOSITORY_ROOT / "results" / "top_confusions.csv").open(
            encoding="utf-8",
            newline="",
        ) as handle:
            confusion_rows = list(csv.DictReader(handle))

        self.assertEqual(len(report_rows), 10)
        self.assertEqual(sum(int(row["support"]) for row in report_rows), 10_000)
        correct = sum(
            round(float(row["recall"]) * int(row["support"]))
            for row in report_rows
        )
        self.assertEqual(correct, 6_118)
        self.assertEqual(metrics["evaluation"]["correct_predictions"], correct)
        self.assertEqual(
            metrics["evaluation"]["misclassifications"],
            10_000 - correct,
        )
        self.assertAlmostEqual(
            metrics["evaluation"]["phase_1"]["accuracy"],
            correct / 10_000,
            places=12,
        )
        self.assertAlmostEqual(
            round(sum(float(row["precision"]) for row in report_rows) / 10, 3),
            metrics["evaluation"]["macro_average"]["precision"],
            places=3,
        )
        self.assertAlmostEqual(
            round(sum(float(row["recall"]) for row in report_rows) / 10, 3),
            metrics["evaluation"]["macro_average"]["recall"],
            places=3,
        )
        self.assertAlmostEqual(
            round(sum(float(row["f1_score"]) for row in report_rows) / 10, 3),
            metrics["evaluation"]["macro_average"]["f1_score"],
            places=3,
        )

        selected_models = [row for row in model_rows if row["selected"] == "true"]
        self.assertEqual(len(selected_models), 1)
        self.assertEqual(selected_models[0]["phase"], "phase_1")
        self.assertAlmostEqual(
            float(selected_models[0]["test_accuracy"]),
            metrics["evaluation"]["phase_1"]["accuracy"],
            places=12,
        )
        self.assertEqual(sum(int(row["count"]) for row in confusion_rows), 1_874)
        self.assertEqual(confusion_rows[0]["true_label"], "cat")
        self.assertEqual(confusion_rows[0]["predicted_label"], "dog")

    def test_json_and_csv_artifacts_are_structurally_valid(self):
        json_paths = [
            "results/metrics.json",
            "results/preprocessing_config.json",
            "results/training_history_phase1.json",
            "results/training_history_phase2.json",
        ]
        for relative_path in json_paths:
            parsed = json.loads(
                (REPOSITORY_ROOT / relative_path).read_text(encoding="utf-8")
            )
            self.assertIsInstance(parsed, dict)

        for phase in ("phase1", "phase2"):
            history = json.loads(
                (
                    REPOSITORY_ROOT
                    / "results"
                    / f"training_history_{phase}.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(
                {key: len(values) for key, values in history.items()},
                {"accuracy": 10, "loss": 10, "val_accuracy": 10, "val_loss": 10},
            )

        for relative_path in (
            "results/classification_report.csv",
            "results/model_comparison.csv",
            "results/top_confusions.csv",
        ):
            with (REPOSITORY_ROOT / relative_path).open(
                encoding="utf-8",
                newline="",
            ) as handle:
                rows = list(csv.reader(handle))
            self.assertGreater(len(rows), 1)
            self.assertTrue(all(len(row) == len(rows[0]) for row in rows))

    def test_requirements_cover_all_third_party_notebook_imports(self):
        notebook = load_notebook()
        imported_roots = set()
        for cell in notebook["cells"]:
            if cell.get("cell_type") != "code":
                continue
            tree = ast.parse("".join(cell.get("source", [])))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported_roots.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported_roots.add(node.module.split(".")[0])

        third_party = imported_roots - {
            "collections",
            "datetime",
            "json",
            "os",
            "pickle",
            "platform",
            "random",
            "sys",
            "google",  # supplied by the documented Google Colab runtime
        }
        with (REPOSITORY_ROOT / "pyproject.toml").open("rb") as handle:
            dependencies = tomllib.load(handle)["project"]["dependencies"]
        requirements = set()
        for dependency in dependencies:
            self.assertRegex(dependency, r"^[\w.-]+==[\d.]+$")
            requirements.add(dependency.split("==")[0].lower())
        package_to_import = {"scikit-learn": "sklearn"}
        covered_imports = {package_to_import.get(name, name) for name in requirements}
        self.assertEqual(third_party, covered_imports)

    def test_public_text_contains_no_secrets(self):
        findings = []
        for relative_path in sorted(public_candidate_paths()):
            path = REPOSITORY_ROOT / relative_path
            if path.suffix.lower() not in TEXT_SUFFIXES or path.stat().st_size > 5_000_000:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for label, pattern in SECRET_PATTERNS.items():
                if pattern.search(text):
                    findings.append(f"{relative_path}: {label}")
        self.assertEqual(findings, [])

    def test_local_readme_links_resolve_inside_public_tree(self):
        readme = (REPOSITORY_ROOT / "README.md").read_text(encoding="utf-8")
        public_paths = public_candidate_paths()
        local_targets = []
        for raw_target in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", readme):
            target = raw_target.strip().strip("<>").split("#", 1)[0]
            if not target or re.match(r"^[a-z][a-z0-9+.-]*://", target, re.I):
                continue
            relative_target = Path(unquote(target)).as_posix().rstrip("/")
            local_targets.append(relative_target)
            resolved = REPOSITORY_ROOT / relative_target
            self.assertTrue(resolved.exists(), target)
            if resolved.is_file():
                self.assertIn(relative_target, public_paths)
        self.assertTrue(local_targets)


if __name__ == "__main__":
    unittest.main()
