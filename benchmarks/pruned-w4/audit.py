"""Compare two compiled pipeline drivers on a Linux host under the same CPU affinity."""
import argparse
import csv
import gzip
import hashlib
from pathlib import Path
import re
import tempfile
import time

from run import measure


def compare(serial, parallel, output):
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp, (output / "audit.csv").open("w") as times, \
            gzip.open(output / "audit-rss.csv.gz", "wt") as samples:
        directory = Path(tmp)
        data, rss = csv.writer(times), csv.writer(samples)
        keys = ["pair", "arm", "rows"]
        data.writerow(keys + ["signatures", "keygen_sign_ms", "verify_pack_ms", "audit_ms",
                              "command_ms", "peak_kib", "witness_sha256"])
        rss.writerow(keys + ["elapsed_ms", "monotonic_s", "rss_kib"])
        expected = {}
        for pair in range(13):
            for rows in ((16384, 262144) if pair % 2 == 0 else (262144, 16384)):
                arms = [("serial", serial), ("parallel", parallel)]
                for arm, exe in (arms if pair % 2 else reversed(arms)):
                    key = [pair, arm, rows]
                    count = rows // 87
                    witness = directory / f"wots_rs32_{rows}_{count}sigs.bin"
                    witness.unlink(missing_ok=True)
                    start = time.monotonic()
                    log, peak = measure([exe, "--nt=8", f"--n={rows}", f"--export-dir={directory}"],
                                        directory, rss, key)
                    elapsed = (time.monotonic() - start) * 1000
                    timing = re.search(r"KeyGen\+Sign:\s*([\d.]+) ms.*Verify\+Pack:\s*([\d.]+) ms"
                                       r".*Audit:\s*([\d.]+) ms.*Tamper: 4/4 PASS", log)
                    raw = witness.read_bytes()
                    digest = hashlib.sha256(raw).hexdigest()
                    if (not timing or len(raw) != rows * 64 or any(raw[count * 87 * 64:])
                            or expected.setdefault(rows, digest) != digest):
                        raise ValueError(f"Pipeline validation failed for {key}")
                    data.writerow([*key, count, *timing.groups(), round(elapsed, 3), peak, digest])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serial", type=Path)
    parser.add_argument("parallel", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.serial.resolve(), args.parallel.resolve(), args.output)
