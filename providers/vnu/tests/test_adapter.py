"""Run after `bin/cw add vnu`: .cw/envs/vnu/bin/python -I providers/vnu/tests/test_adapter.py"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

PROVIDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(PROVIDER))
ADAPTER = os.path.join(PROVIDER, "src", "adapter.py")
BIN = os.environ.get("CW_BIN_DIR") or os.path.join(sys.prefix, "bin")
SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">\n%s\n</svg>'


class Validate(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def call(self, content, name="drawing.svg", capability="vector.svg.validate@1"):
        path = os.path.join(self.folder, name)
        with open(path, "wb") as f:
            f.write(content if isinstance(content, bytes) else content.encode("utf-8"))
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": capability, "settings": {}, "output_dir": self.folder,
            "inputs": {"vector": {"path": path, "format": "svg"}}}}
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8", timeout=120,
                              env={**os.environ, "CW_BIN_DIR": BIN})
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout)

    def report(self, content, **options):
        reply = self.call(content, **options)
        self.assertNotIn("error", reply)
        output = reply["result"]["outputs"]["report"]
        with open(output["path"], encoding="utf-8") as f:
            report = json.load(f)
        for key in ("valid", "errors", "warnings"):
            self.assertEqual(output["props"][key], report[key])
        self.assertEqual(report["errors"] + report["warnings"], len(report["findings"]))
        self.assertEqual(report["valid"], report["errors"] == 0)
        return report

    def test_a_good_drawing_is_valid(self):
        with open(os.path.join(ROOT, "conformance", "fixtures", "vector", "mark.svg"), "rb") as f:
            report = self.report(f.read())
        self.assertEqual(report, {"valid": True, "errors": 0, "warnings": 0, "findings": []})

    def test_each_problem_is_listed_with_its_place(self):
        report = self.report(SVG % ('<rect widht="5" height="5"/>\n<foo/>\n<path d="M0 0 Q"/>\n'
                                    '<g id="a"/>\n<g id="a"/>'))
        lines = {}
        for finding in report["findings"]:
            if finding["severity"] == "error":
                lines.setdefault(finding["line"], []).append(finding["message"])
        self.assertEqual(sorted(lines), [2, 3, 4, 6])
        for line, word in ((2, "widht"), (3, "foo"), (4, "M0 0 Q"), (6, "duplicate ID")):
            self.assertIn(word, lines[line][0])
        rect = report["findings"][0]
        self.assertEqual((rect["column"], rect["end_line"], rect["end_column"]), (1, 2, 28))

    def test_broken_markup_is_a_finding_not_a_failure(self):
        report = self.report(SVG % "<g><rect></g>")
        self.assertFalse(report["valid"])
        self.assertIn("mismatched tag", report["findings"][-1]["message"])
        self.assertEqual(report["findings"][-1]["line"], 2)
        self.assertFalse(self.report("")["valid"])

    def test_a_missing_namespace_says_what_to_add(self):
        report = self.report('<svg><rect width="1" height="1"/></svg>')
        self.assertIn('xmlns="http://www.w3.org/2000/svg"', report["findings"][0]["message"])

    def test_another_kind_of_file_is_named(self):
        self.assertIn("<html>", self.report("<html><body/></html>")["findings"][0]["message"])

    def test_editor_data_from_inkscape_is_only_a_warning(self):
        report = self.report('<svg xmlns="http://www.w3.org/2000/svg" '
                             'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape">'
                             '<g inkscape:label="Layer 1"/></svg>')
        self.assertTrue(report["valid"])
        self.assertEqual(report["warnings"], 1)

    def test_other_encodings_and_names(self):
        text = '<?xml version="1.0" encoding="UTF-16"?>' + SVG % "<title>نام</title>"
        self.assertTrue(self.report(text.encode("utf-16"), name="نام é #1%20.svg")["valid"])
        self.assertIn("é", self.report(SVG % '<é/>')["findings"][0]["message"])

    def test_deep_nesting_is_checked(self):
        self.assertTrue(self.report(SVG % ("<g>" * 20000 + "</g>" * 20000))["valid"])

    def test_expanding_entities_are_refused(self):
        entities = "".join(f'<!ENTITY e{i + 1} "{f"&e{i};" * 10}">' for i in range(9))
        bomb = f'<!DOCTYPE svg [<!ENTITY e0 "{"x" * 50}">{entities}]>' + SVG % "<text>&e9;</text>"
        self.assertIn("entities", self.call(bomb)["error"]["message"])

    def test_compressed_file_and_unknown_utility_are_refused(self):
        self.assertIn("SVGZ", self.call(b"\x1f\x8b\x08\x00")["error"]["message"])
        self.assertEqual(self.call(SVG % "", capability="vector.svg.other@1")["error"]["data"]["code"],
                         "provider.unsupported")


if __name__ == "__main__":
    unittest.main()
