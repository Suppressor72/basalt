"""Fixture tests for tools/check_hotpath.py (fork-local lint).

    python3 -m unittest tools.test_check_hotpath
"""
import importlib.util
import pathlib
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("check_hotpath", ROOT / "tools" / "check_hotpath.py")
ch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ch)


def make_tree(root):
    (root / "src/kernels/cuda").mkdir(parents=True)
    (root / "src/models/qwen4exp/decode").mkdir(parents=True)
    (root / "src/kernels/cuda/run.cu").write_text(
        "void f() { cudaDeviceSynchronize(); }\nvoid g() { cudaStreamSynchronize(s); }\n", encoding="utf-8")
    (root / "src/models/qwen4exp/decode/loadthing_load.cpp").write_text(
        "void h() { cudaDeviceSynchronize(); }\n", encoding="utf-8")


class ScrubTest(unittest.TestCase):
    def test_comments_and_literals_are_not_calls(self):
        text = ("// cudaDeviceSynchronize();\n"
                "/* cudaMalloc(x); */\n"
                "const char *s = \"cudaStreamSynchronize(s)\";\n"
                "void f() { cudaDeviceSynchronize(); } // trailing cudaFree(p);\n"
                "char c = '(';\n")
        self.assertEqual(ch.scrub(text).count("cudaDeviceSynchronize("), 1)
        self.assertNotIn("cudaMalloc(", ch.scrub(text))
        self.assertNotIn("cudaStreamSynchronize(", ch.scrub(text))
        self.assertNotIn("cudaFree(", ch.scrub(text))


class ScanTest(unittest.TestCase):
    def test_execution_header_is_scanned(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            make_tree(root)
            (root / "src/models/qwen4exp/prefill").mkdir(parents=True, exist_ok=True)
            (root / "src/models/qwen4exp/prefill/run.hpp").write_text(
                "inline void drain(cudaStream_t s) { cudaStreamSynchronize(s); }\n", encoding="utf-8")
            counts = ch.count_violations(root)
            self.assertEqual(counts[("src/models/qwen4exp/prefill/run.hpp", "stream-sync")], 1)

    def test_counts_and_cold_exclusion(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            make_tree(root)
            counts = ch.count_violations(root)
            self.assertEqual(counts[("src/kernels/cuda/run.cu", "device-sync")], 1)
            self.assertEqual(counts[("src/kernels/cuda/run.cu", "stream-sync")], 1)
            self.assertNotIn(("src/models/qwen4exp/decode/loadthing_load.cpp", "device-sync"), counts)


class AllowlistTest(unittest.TestCase):
    def test_parse_and_malformed(self):
        table = ch.parse_allowlist("# comment\nsrc/a.cu\talloc\t3 # two frees\n")
        self.assertEqual(table, {("src/a.cu", "alloc"): 3})
        with self.assertRaises(RuntimeError):
            ch.parse_allowlist("src/a.cu alloc 3\n")
        with self.assertRaises(RuntimeError):
            ch.parse_allowlist("src/a.cu\tbogus\t3\n")


class GateTest(unittest.TestCase):
    def run_gate(self, root, allow_text):
        allow = root / "hotpath.allow"
        allow.write_text(allow_text, encoding="utf-8")
        return ch.main(["check_hotpath.py", "--src", str(root), "--allowlist", str(allow)])

    def test_pass_at_allowlist_and_fail_on_growth(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            make_tree(root)
            self.assertEqual(self.run_gate(root, "src/kernels/cuda/run.cu\tdevice-sync\t1\n"
                                                 "src/kernels/cuda/run.cu\tstream-sync\t1\n"), 0)
            (root / "src/kernels/cuda/run.cu").write_text(
                "void f() { cudaDeviceSynchronize(); cudaDeviceSynchronize(); }\n", encoding="utf-8")
            self.assertEqual(self.run_gate(root, "src/kernels/cuda/run.cu\tdevice-sync\t1\n"), 1)

    def test_new_file_held_to_zero(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            make_tree(root)
            self.assertEqual(self.run_gate(root, ""), 1)


if __name__ == "__main__":
    unittest.main()
