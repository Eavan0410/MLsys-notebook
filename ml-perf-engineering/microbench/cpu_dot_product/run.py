# runs the five dot products at two sizes and writes one JSON line per run
# python run.py --build ../../build --out ../../results/dot_product.jsonl
import argparse
import json
import platform
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
SIZES = [(1_000_000, 1000), (300_000_000, 20)]
PAT = re.compile(r"N: (\d+) <T>: ([\d.]+) sec B: ([\d.]+) GB/sec F: ([\d.]+) FLOP/sec")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default="../../build")
    ap.add_argument("--out", default="../../results/dot_product.jsonl")
    args = ap.parse_args()
    build = Path(args.build)

    progs = [("C loop", [str(build / "dp1")]), ("C unrolled x4", [str(build / "dp2")]),
             ("MKL cblas_sdot", [str(build / "dp3")]), ("Python loop", [sys.executable, str(HERE / "dp4.py")]),
             ("numpy.dot", [sys.executable, str(HERE / "dp5.py")])]
    cpu = platform.processor() or platform.machine()
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except (OSError, StopIteration):
        pass

    lines = []
    for name, cmd in progs:
        if not Path(cmd[-1]).exists():
            print(f"skip {name}: {cmd[-1]} not built")
            continue
        for n, reps in SIZES:
            if name == "Python loop":
                reps = 20 if n == 1_000_000 else 4  # 0.25 s / 75 s per pass, the mean still uses the second half
            out = subprocess.run(cmd + [str(n), str(reps)], capture_output=True, text=True).stdout
            m = PAT.search(out)
            if not m:
                print(f"{name} N={n}: could not parse output:\n{out}")
                continue
            row = {"bench": "dot_product", "variant": name, "n": n, "reps": reps, "cpu": cpu,
                   "time_s": float(m.group(2)), "gbps": float(m.group(3)), "gflops": float(m.group(4)) / 1e9}
            lines.append(json.dumps(row))
            print(lines[-1])
    Path(args.out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
