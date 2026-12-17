"""Reproduce the integrated CPU timings from the repository root."""
import argparse
import csv
import hashlib
import itertools
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ryzen-9700x"))
from run import METRICS, build

BASE = "72641198cf0e8eb567cd14343591948aa7f5f76c"


def compile_arm(directory, family, log_size, arm):
    stem = "mithril_rs32" if family == "rs32" else "mithril_cpu_final"
    source_path = Path("experiments") / (stem + "_opt.c")
    source = None
    if arm == "stock":
        source = subprocess.check_output(["git", "show", f"{BASE}:{source_path}"], text=True)
    if arm == "replay4":
        patched = directory / "patched.c"
        subprocess.run(["patch", "-s", "-o", str(patched), str(source_path),
                        "-i", str(HERE / "rs32-replay4.patch")], check=True)
        source = patched.read_text()
    implementation = "reference" if arm == "reference" else "optimized"
    return build(directory, family, log_size, implementation, source=source)


def measure(output, log_size):
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as work, (output / "samples.csv").open("w") as observations, \
            (output / "passes.csv").open("w") as validations:
        samples = csv.writer(observations)
        passes = csv.writer(validations)
        samples.writerow(["family", "arm", "pass", *METRICS])
        passes.writerow(["family", "arm", "pass", "peak_rss_kib", "decode_ms", "frob_ms",
                         "fri_ms", "wire_bytes", "wire_sha256"])
        for family in ("rs32", "wide"):
            arms = ["reference", "stock", "candidate"] if log_size == 14 else ["stock", "candidate"]
            if log_size == 18 and family == "rs32":
                arms.append("replay4")
            binaries = {}
            for arm in arms:
                directory = Path(work) / (family + "-" + arm)
                directory.mkdir()
                binaries[arm] = compile_arm(directory, family, log_size, arm)
            expected = None
            if family == "rs32":
                fixture, = Path("rs32_fixtures").glob(f"mithril_rs{log_size+3}_*_indep_radix448.bin")
                expected = fixture.read_bytes()
            orders = itertools.permutations(arms) if len(arms) == 3 else (arms, arms[::-1], arms[::-1], arms)
            iterations = 27 if log_size == 14 else 12
            for number, order in enumerate(orders, 1):
                for arm in order:
                    binary = binaries[arm]
                    options = ["--nt=8", "--rs=3"] if family == "rs32" else ["--global", "--rs=4"]
                    command = ["/usr/bin/time", "-o", "peak", "-f", "%M", "taskset", "-c", "0",
                               str(binary), *options, "--pow=0", "--wl=0", f"--iters={iterations}"]
                    log = subprocess.check_output(command, cwd=binary.parent, text=True)
                    rows = [line.split(",")[1:] for line in log.splitlines() if line.startswith("OBS,")]
                    proof = (binary.parent / "final.bin").read_bytes()
                    if [int(r[0]) for r in rows] != list(range(iterations)) or "Tamper: 7/7" not in log:
                        raise ValueError(f"Incomplete observations or tamper checks for {family}/{arm}")
                    if not proof or (expected is not None and proof != expected):
                        raise ValueError(f"Different proof bytes for {family}/{arm}")
                    expected = proof
                    phases = re.search(r"Dec\+ZC=([\d.]+) \| RS\+Frob=([\d.]+) \| FRI\+MP=([\d.]+)", log)
                    peak = int((binary.parent / "peak").read_text())
                    key = [family, arm, number]
                    samples.writerows(key + row for row in rows)
                    passes.writerow([*key, peak, *phases.groups(), len(proof), hashlib.sha256(proof).hexdigest()])
                print(f"{family}: pass {number} complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new results directory")
    parser.add_argument("--log-size", type=int, choices=(14, 18), default=14)
    args = parser.parse_args()
    measure(args.output, args.log_size)
