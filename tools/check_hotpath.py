#!/usr/bin/env python3
"""Local fork lint: no new device-wide syncs or allocations in hot paths.

Scans the execution-path sources (kernel launches, prefill, decode run
and verify) for `cudaDeviceSynchronize`, `cudaStreamSynchronize`, and
raw `cudaMalloc`/`cudaFree`/`cudaMallocHost`/`cudaHostAlloc` call sites.
`tools/hotpath.allow` records, per file and pattern, the count of
existing call sites with a reason; the gate fails only when a count
grows, so legacy load/setup code inside execution files stays legal
while new syncs/allocations in run paths are caught at review time.
Fork-added files are absent from the allowlist and therefore held to
zero. This check is fork-local on purpose and is not part of the
upstream spill-gate change.

Usage: check_hotpath.py [--src DIR] [--allowlist PATH] [--list]
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_ALLOWLIST = ROOT / "tools" / "hotpath.allow"

PATTERNS = {
    "device-sync": re.compile(r"\bcudaDeviceSynchronize\s*\("),
    "stream-sync": re.compile(r"\bcudaStreamSynchronize\s*\("),
    "alloc": re.compile(r"\b(?:cudaMalloc|cudaFree|cudaMallocHost|cudaHostAlloc)\s*\("),
}

# Execution paths: kernel bodies and the run-side drivers that launch
# them per token/chunk. Load/plan/setup files inside these trees are
# cold and excluded by name below.
GLOBS = [
    "src/kernels/cuda/**/*.cu",
    "src/kernels/cuda/**/*.cuh",
    "src/prefill/**/*.cu",
    "src/prefill/**/*.cpp",
    "src/models/qwen4exp/decode/**/*.cpp",
    "src/models/qwen4exp/prefill/**/*.cpp",
    "src/models/qwen4exp/prefill/**/*.cu",
    "src/models/qwen4exp/kernels/**/*.cu",
    "src/models/qwen4exp/kernels/**/*.cuh",
]
EXPLICIT_FILES = ["src/core/peer_experts_run.cpp"]
COLD_SUFFIXES = ("_load.cpp", "_plan.cpp", "memory_plan.cpp", "_test.cpp")


def execution_files(src_root):
    found = set()
    for glob in GLOBS:
        for p in src_root.glob(glob):
            if p.is_file():
                found.add(p)
    for rel in EXPLICIT_FILES:
        p = src_root / rel
        if p.is_file():
            found.add(p)
    return sorted(p for p in found if not p.name.endswith(COLD_SUFFIXES))


def count_violations(src_root):
    """(relative path, pattern) -> count over execution files."""
    counts = {}
    for path in execution_files(src_root):
        text = path.read_text(encoding="utf-8", errors="replace")
        rel = path.relative_to(src_root).as_posix()
        for name, rx in PATTERNS.items():
            n = len(rx.findall(text))
            if n:
                counts[(rel, name)] = n
    return counts


def parse_allowlist(text):
    allowed = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        body = line.split("#", 1)[0].strip()
        parts = body.split("\t")
        if len(parts) != 3:
            raise RuntimeError(f"malformed allowlist line (expected '<path>\\t<pattern>\\t<count>'): {line!r}")
        rel, pattern, count = parts
        if pattern not in PATTERNS:
            raise RuntimeError(f"unknown pattern {pattern!r} in allowlist line: {line!r}")
        allowed[(rel, pattern)] = int(count)
    return allowed


def format_counts(counts):
    return "\n".join(f"{rel}\t{name}\t{counts[(rel, name)]}"
                     for rel, name in sorted(counts)) + "\n"


def main(argv=None):
    argv = sys.argv if argv is None else argv
    args = argv[1:]
    src_root = ROOT
    allowlist_path = DEFAULT_ALLOWLIST
    listing = "--list" in args
    i = 0
    while i < len(args):
        if args[i] == "--src" and i + 1 < len(args):
            src_root = pathlib.Path(args[i + 1])
            i += 2
        elif args[i] == "--allowlist" and i + 1 < len(args):
            allowlist_path = pathlib.Path(args[i + 1])
            i += 2
        elif args[i] == "--list":
            i += 1
        else:
            print(f"usage: check_hotpath.py [--src DIR] [--allowlist PATH] [--list] (bad arg {args[i]!r})",
                  file=sys.stderr)
            return 2
    if not src_root.is_dir():
        print(f"source directory not found: {src_root}", file=sys.stderr)
        return 1
    files = execution_files(src_root)
    if not files:
        print(f"error: no execution files found under {src_root}", file=sys.stderr)
        return 1
    counts = count_violations(src_root)
    if listing:
        sys.stdout.write(format_counts(counts))
        return 0
    try:
        allowed = parse_allowlist(allowlist_path.read_text(encoding="utf-8"))
    except (OSError, RuntimeError, ValueError) as e:
        print(f"error: cannot read allowlist {allowlist_path}: {e}", file=sys.stderr)
        return 1
    bad = []
    for (rel, name), n in sorted(counts.items()):
        if n > allowed.get((rel, name), 0):
            bad.append((rel, name, n, allowed.get((rel, name), 0)))
    for rel, name, n, have in bad:
        print(f"hot-path {name} grew: {n} site(s) (allowlist {have}) {rel}")
    if bad:
        print(f"{len(bad)} file/pattern(s) grew past {allowlist_path.name}; "
              f"remove the call or raise the allowlist count with a reason in the same change")
        return 1
    total = sum(counts.values())
    print(f"hot-path call sites within allowlist ({total} allowlisted site(s) in {len(files)} execution files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
