#!/usr/bin/env python3
"""Deploy / roll back the alert cap on main, the H200 workers and B300. See README.md.

  capkit.py status                       what every worker has now (changes nothing)
  capkit.py deploy [--go] [--while-running] [--no-image] [--only w1,w2]   without --go: only shows what would be done
       --while-running  running jobs keep the old code, jobs started later use the cap; nothing is restarted
       --no-image       leave the H200 docker images for later (run deploy --go again after the shift)
  capkit.py off [exam]                   caps off (all, or one exam) within ~60 s, no restart; for use in a shift
  capkit.py full                         off, then every worker's own old detector file back; no restart
"""
import base64
import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))                    # script-server
sys.path.insert(0, HERE)
from patch_detector import patch  # noqa: E402

KIT = os.environ.get("ALERT_CAP_KIT", "/data/cctv_dev/repo_baks/alert_cap_20261223")   # backups + state
HOSTS = os.environ.get("ALERT_CAP_HOSTS", "/data/cctv_dev/repo_baks/fleet10_20261220/hosts.sh")
IMAGE, TAG = os.environ.get("ALERT_CAP_IMAGE", "script-server-script-server"), "alert_cap_20261223"
TIMEOUT = int(os.environ.get("ALERT_CAP_TIMEOUT", "60"))
RETRY_WAIT = float(os.environ.get("ALERT_CAP_RETRY_WAIT", "3"))
md5 = lambda b: hashlib.md5(b).hexdigest()


class Fail(Exception):
    pass


def load_targets():
    """[{name, kind, code, caps, ...}]. code = the scripts/detection folder, caps = its settings file."""
    if os.environ.get("ALERT_CAP_TARGETS"):                      # tests
        with open(os.environ["ALERT_CAP_TARGETS"]) as f:
            return json.load(f)
    code = f"{REPO}/scripts/detection"
    out = [{"name": "main", "kind": "local", "code": code, "caps": f"{code}/alert_caps.json", "jobs": code}]
    dump = subprocess.run(["bash", "-c", f'. {HOSTS}; for h in "${{ALL[@]}}"; do printf "%s\\t%s\\t%s\\n" $h "${{WN[$h]}}" "${{PW[$h]}}"; done'],
                          capture_output=True, text=True, check=True).stdout
    for line in dump.splitlines():
        h, name, pw = line.split("\t")
        out.append({"name": name, "kind": "h200", "ip": f"192.168.19.{h}", "pw": pw,
                    "container": f"cctv_script_server_worker_{name}", "code": "/app/scripts/detection",
                    "caps": "/app/data/alert_caps.json", "image": True, "jobs": "/app/scripts/detection"})
    code = "/localstorage/data/cctv_fleet/code/scripts/detection"
    out.append({"name": "b300", "kind": "ssh", "host": "b300", "code": code, "caps": f"{code}/alert_caps.json",
                "job_containers": [f"cctv_b300_w{n}" for n in range(7, 15)], "jobs": "/app/scripts/detection"})
    return out


# ---------------------------------------------------------------- talking to a worker
def _cmd(t, on_host):
    ssh = ["-o", "StrictHostKeyChecking=no", "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=10"]
    inner = "sh -s" if on_host or "container" not in t else f"docker exec -i {t['container']} sh -s"
    if t["kind"] in ("local", "docker"):
        return ["sh", "-c", inner], {}
    if t["kind"] == "ssh":
        return ["ssh", "-o", "BatchMode=yes", *ssh, t["host"], inner], {}
    return (["sshpass", "-e", "ssh", "-o", "PubkeyAuthentication=no", *ssh, f"root@{t['ip']}", inner],
            {"SSHPASS": t["pw"]})


def sh(t, script, on_host=False, timeout=None, tries=3):
    """Run a script on the worker; {key: value} of its '@@key=value' lines. It must reach '@@done'."""
    cmd, env = _cmd(t, on_host)
    why = ""
    for n in range(tries):
        if n:
            time.sleep(RETRY_WAIT)
        try:
            r = subprocess.run(cmd, input=("set -e\n" + script + "\necho @@done=1\n").encode(), capture_output=True,
                               timeout=timeout or TIMEOUT, env={**os.environ, **env})
        except subprocess.TimeoutExpired:
            why = "no answer in time"
            continue
        out = dict(line[2:].split("=", 1) for line in r.stdout.decode(errors="replace").splitlines()
                   if line.startswith("@@") and "=" in line)
        if out.get("done"):
            return out
        why = (r.stderr.decode(errors="replace").strip().splitlines() or ["no answer"])[-1][:160]
        if "is not running" in why or "No such container" in why:
            raise Fail("CONTAINER STOPPED")
    raise Fail(f"NOT REACHED: {why}")


def put(path, data):
    """Script that replaces a file in one step (a reader sees the old or the new file, never half of one)."""
    b64 = base64.encodebytes(data).decode()
    return (f"t='{path}.capkit.'$$\nif [ -e '{path}' ]; then cp -p '{path}' \"$t\"; fi\n"
            f"base64 -d > \"$t\" <<'EOB64'\n{b64}EOB64\n"
            f"[ \"$(md5sum < \"$t\" | cut -c1-32)\" = {md5(data)} ]\nmv -f \"$t\" '{path}'\n")


def look(t):
    s = [f"cd '{t['code']}'"]
    for key, path in (("det", "unified_detector.py"), ("cap", "alert_cap.py"), ("caps", t["caps"])):
        s.append(f"if [ -e '{path}' ]; then echo \"@@{key}=$(md5sum < '{path}' | cut -c1-32)\"; else echo @@{key}=; fi")
    s.append(f"if [ -e '{t['caps']}' ]; then echo \"@@json=$(base64 < '{t['caps']}' | tr -d '\\n')\"; fi")
    st = sh(t, "\n".join(s))
    st["raw"] = base64.b64decode(st["json"]) if st.get("json") else None
    return st


def fetch(t, path):
    return base64.b64decode(sh(t, f"echo \"@@b=$(base64 < '{path}' | tr -d '\\n')\"")["b"])


def jobs(t):
    """Detection pipelines running now."""
    one = ("n=0; for p in /proc/[0-9]*; do if tr '\\0' ' ' < $p/cmdline 2>/dev/null | "
           f"grep -q '{t['jobs']}/pipeline/[m]aster_pipeline.py'; then n=$((n+1)); fi; done; echo $n")
    if t.get("job_containers"):
        total = "+".join(f"$(docker exec {c} sh -c {json.dumps(one).replace('$', chr(92) + '$')})" for c in t["job_containers"])
        return int(sh(t, f"echo @@n=$(({total}))")["n"])
    return int(sh(t, f"echo \"@@n=$({one})\"")["n"])


# ---------------------------------------------------------------- state of our own deploy
def state_path(t):
    return os.path.join(KIT, "deployed", t["name"], "state.json")


def load_state(t):
    try:
        with open(state_path(t)) as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def save_state(t, **kw):
    st = {**(load_state(t) or {}), **kw}
    os.makedirs(os.path.dirname(state_path(t)), exist_ok=True)
    tmp = state_path(t) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, indent=1)
    os.replace(tmp, state_path(t))


def caps_text(raw):
    if raw is None:
        return "no settings file (cap off)"
    try:
        caps = {e: s for e, s in json.loads(raw).items() if s}
    except Exception:
        return "settings file broken (cap off)"
    return "CAP ON " + json.dumps(caps) if caps else "cap off"


# ---------------------------------------------------------------- commands (each returns ok, text)
def status(t):
    st, d = look(t), load_state(t) or {}
    det = ("cap version" if st["det"] == d.get("new") else "old version" if st["det"] == d.get("orig")
           else "not deployed by this kit" if not d else "UNKNOWN VERSION")
    active = "" if st["det"] == d.get("new") else " (detector does not use it)" if st["raw"] is not None else ""
    return True, f"detector: {det} {st['det'][:8]} | {caps_text(st['raw'])}{active}"


def off(t, exam=None):
    st = look(t)
    if st["raw"] is None:
        return True, "no settings file, cap already off"
    caps = {}
    if exam:
        try:
            caps = {e: s for e, s in json.loads(st["raw"]).items() if e != str(exam)}
        except Exception:
            caps = {}                                            # broken file: turn everything off
    new = (json.dumps(caps) + "\n").encode()
    sh(t, put(t["caps"], new))
    if look(t)["raw"] != new:
        raise Fail("settings file did not change")
    return True, caps_text(new) + ", active within ~60 s"


def full(t):
    _, text = off(t)
    d = load_state(t)
    if not d:
        return True, text + " | nothing deployed by this kit"
    st = look(t)
    if st["det"] == d["new"]:
        with open(os.path.join(os.path.dirname(state_path(t)), "unified_detector.py"), "rb") as f:
            old = f.read()
        if md5(old) != d["orig"]:
            raise Fail("BACKUP DAMAGED, detector left as it is (cap is off)")
        sh(t, put(f"{t['code']}/unified_detector.py", old))
        if look(t)["det"] != d["orig"]:
            raise Fail("detector file did not change (cap is off)")
        text += " | old detector restored"
    elif st["det"] == d["orig"]:
        text += " | old detector already there"
    else:
        raise Fail(f"cap off, but the detector is not the version we deployed ({st['det'][:8]}): SKIPPED, not overwritten")
    if t.get("image") and d.get("image_new"):
        now = sh(t, f"echo \"@@id=$(docker image inspect -f '{{{{.Id}}}}' {IMAGE}:latest)\"", on_host=True)["id"]
        if now == d["image_new"]:
            sh(t, f"docker tag {d['image_old']} {IMAGE}:latest", on_host=True)
            text += " | old image is :latest again"
        elif now != d["image_old"]:
            raise Fail(text + " | IMAGE CHANGED SINCE THE DEPLOY, not touched")
    # alert_cap.py stays: the old detector does not read it, and a detector starting this second may
    return True, text


def deploy(t, go, while_running, image=True):
    n = jobs(t)
    if n and not while_running:
        raise Fail(f"{n} detection job(s) running: deploy after the last shift")
    st, d = look(t), load_state(t)
    if d and st["det"] == d["new"]:
        old, new = None, None
    else:
        old = fetch(t, f"{t['code']}/unified_detector.py")
        if md5(old) != st["det"]:
            raise Fail("detector changed while it was read")
        new = patch(old.decode()).encode()
    with open(os.path.join(REPO, "scripts/detection/alert_cap.py"), "rb") as f:
        module = f.read()
    with open(os.path.join(HERE, "alert_caps.json"), "rb") as f:
        caps = f.read()
    json.loads(caps)
    if not go:
        return True, f"would deploy: {'add the cap to detector ' + md5(old)[:8] if new else 'detector has the cap'}, {caps_text(caps)}"
    if new:                                                      # backup first, and never over an older backup
        folder = os.path.dirname(state_path(t))
        os.makedirs(folder, exist_ok=True)
        if d and d["orig"] != md5(old):
            os.replace(f"{folder}/unified_detector.py", f"{folder}/unified_detector.{d['orig'][:8]}.py")
        with open(f"{folder}/unified_detector.py", "wb") as f:
            f.write(old)
        save_state(t, orig=md5(old), new=md5(new))
    sh(t, put(f"{t['code']}/alert_cap.py", module) + put(t["caps"], caps))
    if new:
        sh(t, put(f"{t['code']}/unified_detector.py", new))
    st = look(t)
    if (st["det"], st["cap"], st["raw"]) != (load_state(t)["new"], md5(module), caps):
        raise Fail("files are not as expected after the copy, run rollback")
    seen = sh(t, f"cd '{t['code']}'; echo \"@@caps=$(python3 -B -c 'import json,alert_cap;print(json.dumps(alert_cap.load_caps()))')\"")
    if json.loads(seen["caps"]) != json.loads(caps):
        raise Fail(f"the module reads other settings: {seen['caps']}, run rollback")
    text = "deployed, " + caps_text(caps)
    if t.get("image") and not image:
        text += " | image NOT saved yet"
    elif t.get("image"):
        ids = sh(t, f"old=$(docker image inspect -f '{{{{.Id}}}}' {IMAGE}:latest)\necho @@old=$old\n"
                    f"docker image inspect {IMAGE}:pre_{TAG} >/dev/null 2>&1 || docker tag $old {IMAGE}:pre_{TAG}\n"   # a named image survives a cleanup
                    f"docker commit --pause=false {t['container']} {IMAGE}:{TAG} >/dev/null\n"
                    f"docker tag {IMAGE}:{TAG} {IMAGE}:latest\necho \"@@new=$(docker image inspect -f '{{{{.Id}}}}' {IMAGE}:latest)\"",
                 on_host=True, timeout=600, tries=1)
        keep = (load_state(t) or {}).get("image_old") or ids["old"]
        save_state(t, image_old=keep, image_new=ids["new"])
        text += " | image saved"
    return True, text


def run(name, fn, targets):
    def one(t):
        try:
            return t["name"], *fn(t)
        except Fail as e:
            return t["name"], False, str(e)
        except Exception as e:
            return t["name"], False, f"ERROR {type(e).__name__}: {e}"
    bad = []
    with cf.ThreadPoolExecutor(len(targets)) as ex:
        for who, ok, text in ex.map(one, targets):
            print(f"{'ok  ' if ok else 'FAIL'} {who:10} {text}", flush=True)
            if not ok:
                bad.append(who)
    print(f"\n{name}: {len(targets) - len(bad)} of {len(targets)} ok" + (f". NOT DONE: {', '.join(bad)}" if bad else ""))
    return 1 if bad else 0


def main(a):
    cmd = a[0] if a else ""
    targets = load_targets()
    if cmd == "status" and len(a) == 1:
        return run("status", status, targets)
    if cmd == "off" and (len(a) == 1 or (len(a) == 2 and a[1].isdigit())):
        return run("off " + " ".join(a[1:]), lambda t: off(t, a[1] if len(a) > 1 else None), targets)
    if cmd == "full" and len(a) == 1:
        return run("full", full, targets)
    if cmd == "deploy" and "--only" in a[:-1]:
        i = a.index("--only")
        want = a[i + 1].split(",")
        a = a[:i] + a[i + 2:]
        if set(want) - {t["name"] for t in targets}:
            print("no such worker:", ", ".join(set(want) - {t["name"] for t in targets}))
            return 2
        targets = [t for t in targets if t["name"] in want]
    if cmd == "deploy" and set(a[1:]) <= {"--go", "--while-running", "--no-image"}:
        return run("deploy" if "--go" in a else "deploy (dry run)",
                   lambda t: deploy(t, "--go" in a, "--while-running" in a, "--no-image" not in a), targets)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
