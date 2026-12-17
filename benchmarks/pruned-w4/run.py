"""Run on Linux from the repository root with CPU affinity set to cores 0-7."""
import argparse
import csv
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile
import time

BASE = "72641198cf0e8eb567cd14343591948aa7f5f76c"
BASELINE_BLOB = "b36b844b908c4cf473bf0375273b7dd93eee5e58"
SCALES = [(8192, 8), (16384, 1), (16384, 8), (65536, 8), (262144, 8)]


def measure(command, directory, rss, key):
    """Sample the child until it exits. GNU time records its high-water RSS."""
    peak = directory / "peak.txt"
    started = time.monotonic()
    with subprocess.Popen(["/usr/bin/time", "-f", "%M", "-o", str(peak), *command],
                          stdout=subprocess.PIPE, text=True) as proc:
        children = Path(f"/proc/{proc.pid}/task/{proc.pid}/children")
        while proc.poll() is None:
            try:
                for pid in children.read_text().split():
                    status = Path(f"/proc/{pid}/status").read_text()
                    current = re.search(r"VmRSS:\s+(\d+)", status)
                    if current:
                        now = time.monotonic()
                        rss.writerow([*key, round(1000 * (now - started), 3), round(now, 6), current[1]])
            except (FileNotFoundError, ProcessLookupError):
                pass
            time.sleep(.002)
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, command)
        return proc.stdout.read(), int(peak.read_text())


def run(out, baseline_header):
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp, (out / "rss.csv").open("w") as rf, \
            (out / "pipeline.csv").open("w") as pf, (out / "pack.csv").open("w") as cf:
        d = Path(tmp)
        common = ["gcc", "-D_POSIX_C_SOURCE=200809L", "-O3", "-march=native", "-I."]
        source = "benchmarks/pruned-w4/compare.c"
        header = d / "baseline.h"
        if baseline_header:
            header.write_bytes(baseline_header.read_bytes())
        else:
            header.write_bytes(subprocess.check_output(["git", "show", BASE + ":wots_pruned_w4.h"]))
        if hashlib.sha1(b"blob " + str(header.stat().st_size).encode() + b"\0" +
                        header.read_bytes()).hexdigest() != BASELINE_BLOB:
            raise ValueError("baseline W4 header differs from main")
        for name, args in [("direct", ["-include", str(header), source]), ("batch", [source]),
                           ("pipeline", ["-Wall", "-Wextra", "-Werror", "experiments/mithril_sig_pipeline.c"])]:
            subprocess.run([*common, *args, "-pthread", "-lm", "-o", d / name], check=True)
        rss, pipeline, pack = map(csv.writer, (rf, pf, cf))
        key = ["pass", "arm", "rows", "threads"]
        rss.writerow(key + ["elapsed_ms", "monotonic_s", "rss_kib"])
        pipeline.writerow(key + ["signatures", "keygen_sign_ms", "verify_pack_ms", "audit_ms", "peak_kib"])
        pack.writerow(key + ["iteration", "monotonic_s", "verify_pack_ms", "peak_kib", "witness_sha256"])
        expected = None
        for p in range(6):
            for rows, nt in (SCALES if p % 2 == 0 else reversed(SCALES)):
                label = [p, "pipeline", rows, nt]
                stdout, peak = measure([d / "pipeline", f"--n={rows}", f"--nt={nt}"], d, rss, label)
                m = re.search(r"KeyGen\+Sign:\s*([\d.]+) ms.*Verify\+Pack:\s*([\d.]+) ms"
                              r".*Audit:\s*([\d.]+) ms.*Tamper: 4/4 PASS", stdout)
                if not m:
                    raise ValueError(stdout)
                pipeline.writerow([*label, rows // 87, *m.groups(), peak])
            order = [("direct", 0), ("batch", 1), ("batch", 8)]
            for binary, nt in (order if p % 2 == 0 else reversed(order)):
                label = [p, binary, 16384, nt or 1]
                witness = d / "witness.bin"
                stdout, peak = measure([d / binary, str(nt), witness], d, rss, label)
                digest = hashlib.sha256(witness.read_bytes()).hexdigest()
                if expected is None:
                    expected = digest
                if digest != expected or len(stdout.splitlines()) != 12:
                    raise ValueError("witness or sample count differs")
                for line in stdout.splitlines():
                    pack.writerow([*label, *line.split(","), peak, digest])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline-header", type=Path)
    args = parser.parse_args()
    run(args.output, args.baseline_header)
