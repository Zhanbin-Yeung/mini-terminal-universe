"""Generate and build mtu-base-<domain>:v1 images from each domain's majority Dockerfile. Run with `python -I`.
Template = Dockerfile of <domain>_task_0001 in the easy archive (hash verified to equal the domain majority by inventory).
At most 2 builds at a time (the Docker host may be shared)."""
import csv, os, re, subprocess, sys, time, json
from concurrent.futures import ThreadPoolExecutor
PYTEST, CTRF = "9.2.0", "0.6.5"   # PyPI latest on 2026-11-24
DOMAINS = ["data_processing", "data_querying", "data_science", "debugging", "dependency_management",
           "file_operations", "scientific_computing", "security", "software_engineering"]
COPY_RE = re.compile(r"^\s*COPY\s+files/\s+/app/?\s*$", re.M)
SRC = "data/tasks/extracted/easy/easy_5000/{d}/{d}_task_0001/environment/Dockerfile"
def gen(d):
    txt = COPY_RE.sub("", open(SRC.format(d=d)).read()).rstrip() + "\n"
    txt = re.sub(r"^WORKDIR /app\s*$", "", txt, flags=re.M).rstrip() + "\n"
    if d == "dependency_management":   # template has no pip at all; test.sh needs it
        txt += "\nRUN apt-get update && apt-get install -y --no-install-recommends python3-pip && rm -rf /var/lib/apt/lists/*\n"
    txt += f"\nRUN pip3 install --break-system-packages pytest=={PYTEST} pytest-json-ctrf=={CTRF}\n"
    txt += "\nLABEL mtu=1\nWORKDIR /app\n"
    os.makedirs(f"vm/base/{d}", exist_ok=True)
    open(f"vm/base/{d}/Dockerfile", "w").write(txt)
def build(d):
    gen(d); t = time.time()
    r = subprocess.run(["nice", "docker", "build", "--label", "mtu=1", "-t", f"mtu-base-{d}:v1", f"vm/base/{d}"], capture_output=True, text=True)
    open(f"vm/base/{d}/build.log", "w").write(r.stdout + r.stderr)
    return d, r.returncode, round(time.time() - t)
if __name__ == "__main__":
    ds = sys.argv[1:] or DOMAINS
    with ThreadPoolExecutor(2) as ex:
        for d, rc, s in ex.map(build, ds): print(d, "rc", rc, f"{s}s", flush=True)
