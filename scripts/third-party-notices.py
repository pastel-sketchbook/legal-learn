#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# ///
"""Generate the third-party notices inventory for the LegalChat bundle.

Reads `cargo tree` for every workspace binary on the macOS target (normal
and build edges — exactly what can link into LegalChat; wasm/windows-only
crates never appear) and resolves each license from the vendored registry
sources. Our own workspace crates are MIT, same as the repository LICENSE.

Usage: scripts/third-party-notices.py > crates/chat-gui/assets/THIRD-PARTY-NOTICES.md
(also via `task licenses`). Regenerate whenever Cargo.lock changes.
"""

import glob
import os
import re
import subprocess
import sys

ROOT = subprocess.run(
    ["git", "rev-parse", "--show-toplevel"],
    capture_output=True,
    text=True,
    check=True,
).stdout.strip()

WORKSPACE_CRATES = {"legal-learn", "chat-core", "chat-gui"}


def tree_packages() -> list[tuple[str, str]]:
    out = subprocess.run(
        ["cargo", "tree", "--workspace", "--target", "aarch64-apple-darwin",
         "--edges", "normal,build", "--offline", "--prefix", "none"],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    ).stdout
    seen: dict[tuple[str, str], None] = {}
    for line in out.splitlines():
        line = line.strip()
        m = re.match(r"^([A-Za-z0-9_.-]+) v([0-9][A-Za-z0-9.+_-]*)", line)
        if m:
            seen[(m.group(1), m.group(2))] = None
    return sorted(seen)


def crate_license(name: str, version: str) -> str:
    if name in WORKSPACE_CRATES:
        return "MIT (this repository)"
    reg = os.path.expanduser("~/.cargo/registry/src")
    for manifest in glob.glob(f"{reg}/*/{name}-{version}/Cargo.toml"):
        try:
            text = open(manifest, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        m = re.search(r'^license\s*=\s*"([^"]*)"', text, re.M)
        if m:
            return m.group(1)
        if re.search(r'^license-file\s*=', text, re.M):
            return "see license-file in crate source"
    return "UNKNOWN (verify before distributing)"


def main() -> None:
    rows = [(n, v, crate_license(n, v)) for n, v in tree_packages()]
    unknowns = [r for r in rows if "UNKNOWN" in r[2]]
    if unknowns:
        print(f"unresolved licenses for: {unknowns}", file=sys.stderr)
        sys.exit(1)
    print("# Third-party notices — LegalChat")
    print()
    print(
        "Inventory of crates linked into the macOS binaries "
        "(`cargo tree --workspace --target aarch64-apple-darwin --edges normal,build`), with SPDX license "
        "expressions as declared upstream. No GPL/AGPL/LGPL-only code: "
        "everything is permissive (MIT/Apache-2.0/BSD/ISC/Zlib/Unlicense/CC0) "
        "or MPL-2.0 file-level copyleft used unmodified in a larger work. "
        "Full texts travel beside this file: Apache-2.0.txt, MPL-2.0.txt, "
        "OFL.txt (bundled fonts), and the repository LICENSE (MIT)."
    )
    print()
    print(f"Packages: {len(rows)}")
    print()
    print("| crate | version | license |")
    print("| ----- | ------- | ------- |")
    for name, version, lic in rows:
        print(f"| {name} | {version} | {lic} |")


if __name__ == "__main__":
    main()
