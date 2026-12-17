"""Run from the repository root on a dedicated Linux Ryzen 7 9700X."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile

ARM_ORDER = (("reference", "optimized"), ("optimized", "reference"),
             ("optimized", "reference"), ("reference", "optimized"))
SIZES = {"rs32": (13, 14, 16, 18), "wide": (14, 16, 17, 18)}
METRICS = ("iteration", "monotonic_s", "prove_ms", "verify_ms", "s1_ms",
           "s2_ms", "s3a_ms", "s4_ms", "s5_ms", "serialize_ms", "rss_kib")
WARMUP = 2
MEASURED = 25


def build(build_dir, family, log_size, arm, source=None):
    narrow = family == "rs32"
    stem = "mithril_rs32" if narrow else "mithril_cpu_final"
    if arm == "optimized":
        stem += "_opt"
    if source is None:
        source = (Path("experiments") / (stem + ".c")).read_text()
    if narrow:
        marker = "pt_tot[it] = pr_arr[it].total; vt_tot[it] = vp_arr[it].total;"
        profile, verify, length = "pr_arr[it]", "vp_arr[it].total", "wlen"
    else:
        marker = "vt[it]=vp.total; vd[it]=vp.v_decode_hdr; vr[it]=vp.v_rs_frob; vf[it]=vp.v_fri_mp;"
        profile, verify, length = "pr", "vp.total", "wlen_med"
    if source.count(marker) != 1:
        raise ValueError("timing loop changed in " + stem)

    # Both timers have stopped here. Sample RSS and save the final verified wire.
    sample = r"""
        struct timespec stamp;
        if (clock_gettime(CLOCK_MONOTONIC, &stamp)) abort();
        FILE *status = fopen("/proc/self/status", "r");
        if (!status) abort();
        long rss = -1;
        char line[256];
        while (fgets(line, sizeof(line), status))
            if (sscanf(line, "VmRSS: %ld kB", &rss) == 1) break;
        fclose(status);
        if (rss < 0) abort();
        printf("OBS,%d,%ld.%09ld,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%ld\n",
               it, (long)stamp.tv_sec, stamp.tv_nsec, PROFILE.total, VERIFY,
               PROFILE.s1, PROFILE.s2, PROFILE.s3a, PROFILE.s4, PROFILE.s5, PROFILE.ser, rss);
        if (it + 1 == n_iters) {
            FILE *wire = fopen("final.bin", "wb");
            if (!wire || fwrite(wbuf, 1, LENGTH, wire) != LENGTH || fclose(wire)) abort();
        }
"""
    sample = sample.replace("PROFILE", profile).replace("VERIFY", verify).replace("LENGTH", length)
    generated = build_dir / (stem + ".c")
    generated.write_text(source.replace(marker, marker + sample))
    binary = build_dir / f"{stem}-{log_size}"
    flags = ["-O3", "-march=native", "-I.", "-Ibinius_gpu", "-Iengine", "-Iexperiments",
             f"-DP1_LOG_HASHES={log_size}"]
    if narrow:
        flags.extend(["-DP1_NARROW_RS32", "-DP1_CAT1_256", "-DP1_FRI_156Q", "-DP1_POW_BITS=0"])
    subprocess.run(["gcc", *flags, str(generated), "-o", str(binary), "-lpthread", "-lm"], check=True)
    return binary


def run(output):
    if not set(range(16)).issubset(os.sched_getaffinity(0)):
        raise RuntimeError("requires CPUs 0 through 15 with CPU n+8 the SMT sibling of CPU n")
    output.mkdir(parents=True, exist_ok=False)
    keys = ["family", "permutations", "workload", "pair", "arm"]
    with tempfile.TemporaryDirectory() as tmp, (output / "samples.csv").open("w") as samples_file, \
            (output / "passes.csv").open("w") as passes_file:
        temp = Path(tmp)
        samples, passes = csv.writer(samples_file), csv.writer(passes_file)
        samples.writerow(keys + list(METRICS))
        passes.writerow(keys + ["order_in_pair", "peak_rss_kib", "wire_bytes", "wire_sha256", "tamper"])
        for family, sizes in SIZES.items():
            for log_size in sizes:
                bins = {arm: build(temp, family, log_size, arm) for arm in ARM_ORDER[0]}
                for workload in ((0, 2) if log_size == 16 else (0,)):
                    expected = None
                    if family == "rs32" and workload == 0:
                        fixtures = list(Path("rs32_fixtures").glob(f"mithril_rs{log_size+3}_*_indep_radix448.bin"))
                        if len(fixtures) != 1:
                            raise ValueError("missing fixture")
                        expected = fixtures[0].read_bytes()
                    for pair, order in enumerate(ARM_ORDER, 1):
                        for position, arm in enumerate(order, 1):
                            key = [family, 2**log_size, workload, pair, arm]
                            options = ["--nt=8", "--rs=3"] if family == "rs32" else ["--global", "--rs=4"]
                            command = ["/usr/bin/time", "-f", "%M", "-o", "peak.txt", "taskset", "-c", "0",
                                       str(bins[arm]), *options, f"--wl={workload}", "--pow=0",
                                       f"--iters={WARMUP + MEASURED}"]
                            result = subprocess.run(command, cwd=temp, check=True, stdout=subprocess.PIPE, text=True)
                            rows = [line.split(",")[1:] for line in result.stdout.splitlines() if line.startswith("OBS,")]
                            if [int(row[0]) for row in rows] != list(range(WARMUP + MEASURED)):
                                raise ValueError("missing observations")
                            tamper = "7/7" if workload == 0 else "8/8"
                            if "Verify: PASS" not in result.stdout or f"Tamper: {tamper}" not in result.stdout:
                                raise ValueError("validation failed")
                            wire = (temp / "final.bin").read_bytes()
                            if not wire or (expected is not None and wire != expected):
                                raise ValueError(f"proof mismatch at {key}")
                            expected = wire
                            if family == "rs32" and arm == "optimized":
                                subprocess.run(["taskset", "-c", "0", str(bins["reference"]), f"--wl={workload}",
                                                "--verify-proof=final.bin"], cwd=temp, check=True, stdout=subprocess.DEVNULL)
                            digest = hashlib.sha256(wire).hexdigest()
                            peak = int((temp / "peak.txt").read_text())
                            passes.writerow(key + [position, peak, len(wire), digest, tamper])
                            samples.writerows(key + row for row in rows)
                            passes_file.flush()
                            samples_file.flush()
                        print(f"{family} N={2**log_size} wl={workload} pair {pair}/4 verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for CSV results")
    run(parser.parse_args().output)
