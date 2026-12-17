"""Compare three RS32 source trees on the Ryzen; compare every proof to the fixture."""
import argparse
import csv
import hashlib
import importlib.util
import itertools
import os
from pathlib import Path
import subprocess
import tempfile

spec = importlib.util.spec_from_file_location(
    "ryzen", Path(__file__).resolve().parents[1] / "ryzen-9700x" / "run.py")
ryzen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ryzen)

def build(tree, directory, lg):
    os.chdir(tree)
    source = Path("experiments/mithril_rs32_opt.c").read_text()
    start = "/* Timed benchmark runs */"
    stop = "pt_tot[it] = pr_arr[it].total; vt_tot[it] = vp_arr[it].total;"
    assert source.count(start) == source.count(stop) == 1
    source = source.replace(start, start + """
    FILE *fixture = fopen("expected.bin", "rb");
    if (!fixture || fseek(fixture, 0, SEEK_END)) abort();
    long expected_len = ftell(fixture);
    if (expected_len <= 0 || fseek(fixture, 0, SEEK_SET)) abort();
    uint8_t *expected = malloc((size_t)expected_len);
    if (!expected || fread(expected, 1, expected_len, fixture) != (size_t)expected_len) abort();
    fclose(fixture);
""")
    source = source.replace(stop, stop + """
        if (wlen != (size_t)expected_len || memcmp(wbuf, expected, wlen)) abort();
        printf("COMMIT,%.6f,%.6f\\n", pr_arr[it].s2_pack, pr_arr[it].s2_enc);
""")
    return ryzen.build(directory, "rs32", lg, "optimized", source=source)

def run(trees, output):
    header = ["hashes", "pass", "position", "arm", *ryzen.METRICS,
              "pack_ms", "encode_ms", "high_water_kib", "wire_sha256"]
    with tempfile.TemporaryDirectory() as temp, output.open("x") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        for lg in (14, 18):
            name, = (trees["candidate"] / "rs32_fixtures").glob(
                f"mithril_rs{lg+3}_*_indep_radix448.bin")
            wire = name.read_bytes()
            digest = hashlib.sha256(wire).hexdigest()
            binaries = {}
            for arm, tree in trees.items():
                directory = Path(temp) / f"{arm}-{lg}"
                directory.mkdir()
                (directory / "expected.bin").write_bytes(wire)
                binaries[arm] = build(tree, directory, lg)
            for repeat, order in enumerate(itertools.permutations(trees)):
                for position, arm in enumerate(order):
                    exe = binaries[arm]
                    count = 22 if lg == 14 else 8
                    log = subprocess.check_output(
                        ["/usr/bin/time", "-f", "%M", "-o", "high-water", "taskset", "-c", "0",
                         exe, "--nt=8", "--wl=0", "--rs=3", "--pow=0", f"--iters={count}"],
                        cwd=exe.parent, text=True)
                    assert "Tamper: 7/7" in log and "Verify: PASS" in log
                    assert (exe.parent / "final.bin").read_bytes() == wire
                    observations = [s.split(",")[1:] for s in log.splitlines() if s.startswith("OBS,")]
                    stages = [s.split(",")[1:] for s in log.splitlines() if s.startswith("COMMIT,")]
                    assert len(observations) == len(stages) == count
                    high_water = int((exe.parent / "high-water").read_text())
                    for obs, stage in zip(observations, stages):
                        writer.writerow([2**lg, repeat, position, arm, *obs, *stage, high_water, digest])
                    stream.flush()
            print(f"{2**lg} hashes passed", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arm in ("main", "prior", "candidate"):
        parser.add_argument("--" + arm, type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run({arm: getattr(args, arm).resolve() for arm in ("main", "prior", "candidate")},
        args.output.resolve())
