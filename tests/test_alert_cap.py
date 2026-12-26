"""Alert cap (23 Dec 2026): percent logic, the patched detector, deploy and rollback on sandbox workers.

Run: venv/bin/python -m pytest tests/test_alert_cap.py -q
Touches no real worker, GPU, DB or image folder. Docker tests need ALERT_CAP_TEST_IMAGE (any image with sh + python3).
"""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
import uuid

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DET = os.path.join(ROOT, "scripts", "detection")
OPS = os.path.join(ROOT, "ops", "alert_cap")
sys.path.insert(0, OPS)
from patch_detector import patch  # noqa: E402

CAPS = {"54": {"entry_exit": 20, "monitor_tamper": 10, "invigilator": 50}, "57": {"entry_exit": 20, "blind_spot": 20}}
md5 = lambda b: hashlib.md5(b).hexdigest()


def old_detector():
    with open(os.path.join(DET, "unified_detector.py"), encoding="utf-8", newline="") as f:
        s = f.read()
    if "from alert_cap import" in s:                 # repo already carries the cap: take it out again
        a, b = s.index("try:\n    from alert_cap import"), s.index("        return True\n") + len("        return True\n")
        s = s[:a] + s[b:]
        s = s.replace("    if not keep_alert(exam_id, shift_id, script_name):\n        return\n", "")
    return s


@pytest.fixture
def cap(tmp_path):
    spec = importlib.util.spec_from_file_location("alert_cap_under_test", os.path.join(DET, "alert_cap.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.CAPS_FILES = [str(tmp_path / "data.json"), str(tmp_path / "code.json")]
    m.RELOAD_S = 0
    m.write = lambda caps, n=1: open(m.CAPS_FILES[n], "w").write(caps if isinstance(caps, str) else json.dumps(caps))
    return m


def kept(m, n, *a):
    return sum(m.keep_alert(*a) for _ in range(n))


# ------------------------------------------------------------------ percent logic
@pytest.mark.parametrize("percent,want", [(0, 0), (10, 100), (20, 200), (33, 330), (50, 500), (100, 1000)])
def test_percent(cap, percent, want):
    cap.write({"54": {"entry_exit": percent}})
    assert abs(kept(cap, 1000, "54", "189", "entry_exit") - want) <= 1


def test_only_listed_exam_and_script(cap):
    cap.write(CAPS)
    assert kept(cap, 100, "54", "189", "phone") == 100
    assert kept(cap, 100, "54", "189", "blind_spot") == 100      # capped for CCE only
    assert kept(cap, 100, "60", "300", "entry_exit") == 100
    assert kept(cap, 100, "57", "197", "blind_spot") == 20
    assert kept(cap, 100, 54, 189, "entry_exit") == 20           # numbers work like text


@pytest.mark.parametrize("bad", ["{broken", "", "[]", '{"54": 5}', '{"54": {"entry_exit": "20"}}',
                                 '{"54": {"entry_exit": 120}}', '{"54": {"entry_exit": -1}}', '{"54": {"entry_exit": NaN}}',
                                 '{"54": {"entry_exit": null}}', None])
def test_bad_or_missing_settings_keep_everything(cap, bad):
    if bad is not None:
        cap.write(bad)
    assert kept(cap, 50, "54", "189", "entry_exit") == 50


def test_change_and_off_without_restart(cap):
    cap.write(CAPS)
    assert kept(cap, 100, "54", "1", "entry_exit") == 20
    cap.write({"54": {"entry_exit": 50}})
    assert kept(cap, 100, "54", "1", "entry_exit") == 50
    cap.write({})
    assert kept(cap, 100, "54", "1", "entry_exit") == 100


def test_data_folder_wins_and_empty_there_means_off(cap):
    cap.write(CAPS, 1)
    cap.write({}, 0)
    assert kept(cap, 50, "54", "1", "entry_exit") == 50


def test_bug_inside_keeps_the_alert(cap, monkeypatch):
    monkeypatch.setattr(cap, "_keep", lambda *a: 1 / 0)
    assert cap.keep_alert("54", "1", "entry_exit") is True


def test_threads(cap):
    cap.write(CAPS)
    cap.RELOAD_S = 60
    got = []
    ts = [threading.Thread(target=lambda: got.append(kept(cap, 1000, "54", "1", "entry_exit"))) for _ in range(8)]
    [t.start() for t in ts], [t.join() for t in ts]
    assert abs(sum(got) - 1600) <= 1


# ------------------------------------------------------------------ patched detector
def test_patch_refuses_an_unknown_or_already_patched_file():
    s = patch(old_detector())
    with pytest.raises(ValueError):
        patch(s)
    with pytest.raises(ValueError):
        patch("print(1)\n")


DRIVER = """
import json, sys
import unified_detector as u
u.SAVE_THREADS = 0
saved = []
u._write_and_report = lambda frame, *job: saved.append(job)
def go(exam, script, folder, n, src):
    before = len(saved)
    for i in range(n):
        u._save_and_report(None, folder=folder, script_name=script, device_id="1", camera_no=str(i % 7), exam_id=exam, shift_id="1", source_type=src)
    return len(saved) - before
out = dict(ssc=go("54", "entry_exit", "entry_exit_detection", 100, "RTSP"), tamper=go("54", "monitor_tamper", "monitor_tamper_detection", 100, "RTSP"),
           phone=go("54", "phone", "phone_detection", 100, "RTSP"), cce=go("57", "blind_spot", "blind_spot_detection", 100, "HLS"),
           cce_phone=go("57", "phone", "phone_detection", 100, "HLS"), fields=len(saved[0]))
print("OUT" + json.dumps(out))
"""


@pytest.mark.parametrize("case", ["cap", "no_module", "no_settings"])
@pytest.mark.parametrize("source", ["repo"] + [p for p in os.environ.get("ALERT_CAP_TEST_DETECTORS", "").split(":") if p])
def test_real_detector_saves_only_the_share(tmp_path, source, case):
    code = tmp_path / "scripts" / "detection"
    code.mkdir(parents=True)
    for n in os.listdir(DET):
        if (n.endswith(".py") and n not in ("unified_detector.py", "alert_cap.py")) or n in ("utils", "workers", "pipeline"):
            os.symlink(os.path.join(DET, n), code / n)
    s = old_detector() if source == "repo" else open(source, encoding="utf-8", newline="").read()
    (code / "unified_detector.py").write_text(patch(s))
    if case != "no_module":
        os.symlink(os.path.join(DET, "alert_cap.py"), code / "alert_cap.py")
    if case != "no_settings":
        (code / "alert_caps.json").write_text(json.dumps(CAPS))
    (code / "driver.py").write_text(DRIVER)
    r = subprocess.run([sys.executable, "-B", "driver.py"], cwd=code, capture_output=True, text=True, timeout=300,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2"})
    line = [x for x in r.stdout.splitlines() if x.startswith("OUT")]
    assert line, r.stderr[-2000:]
    out = json.loads(line[0][3:])
    want = (20, 10, 100, 20, 100) if case == "cap" else (100,) * 5
    assert (out["ssc"], out["tamper"], out["phone"], out["cce"], out["cce_phone"]) == want
    assert out["fields"] == 10


# ------------------------------------------------------------------ deploy + rollback on sandbox workers
class Lab:
    def __init__(self, path):
        self.path, self.targets, self.containers = path, [], []
        self.env = {**os.environ, "ALERT_CAP_KIT": str(path / "kit"), "ALERT_CAP_TARGETS": str(path / "targets.json"),
                    "ALERT_CAP_TIMEOUT": "20", "ALERT_CAP_RETRY_WAIT": "0"}
        self.old = old_detector().encode()

    def local(self, name, detector=None):
        code = self.path / name / "scripts" / "detection"
        code.mkdir(parents=True)
        (code / "unified_detector.py").write_bytes(detector or self.old)
        t = {"name": name, "kind": "local", "code": str(code), "caps": str(code / "alert_caps.json"), "jobs": str(code)}
        self.targets.append(t)
        return code

    def run(self, *a):
        (self.path / "targets.json").write_text(json.dumps(self.targets))
        r = subprocess.run([sys.executable, "-B", os.path.join(OPS, "capkit.py"), *a], env=self.env, capture_output=True,
                           text=True, timeout=200)
        print(r.stdout, r.stderr)
        return r.returncode, r.stdout

    def line(self, out, name):
        return next(x for x in out.splitlines() if x.split()[1:2] == [name])


@pytest.fixture
def lab(tmp_path):
    return Lab(tmp_path)


def test_dry_run_changes_nothing(lab):
    c = lab.local("w1")
    assert lab.run("deploy")[0] == 0
    assert os.listdir(c) == ["unified_detector.py"] and (c / "unified_detector.py").read_bytes() == lab.old
    assert not os.path.exists(lab.path / "kit")


def test_deploy_off_one_exam_off_full(lab):
    a = lab.local("w1")
    b = lab.local("w2", lab.old + b"\n# this worker's own version\n")
    own = (b / "unified_detector.py").read_bytes()
    os.chmod(a / "unified_detector.py", 0o640)
    assert lab.run("deploy", "--go")[0] == 0
    for c in (a, b):
        assert b"keep_alert" in (c / "unified_detector.py").read_bytes()
    assert b"own version" in (b / "unified_detector.py").read_bytes()
    assert os.stat(a / "unified_detector.py").st_mode & 0o777 == 0o640
    assert "CAP ON" in lab.run("status")[1]
    assert lab.run("off", "57")[0] == 0
    with open(os.path.join(OPS, "alert_caps.json")) as f:
        deployed = json.load(f)
    assert "57" in deployed                                                    # else this step proves nothing
    assert json.loads((a / "alert_caps.json").read_text()) == {e: c for e, c in deployed.items() if e != "57"}
    assert lab.run("off")[0] == 0
    assert json.loads((a / "alert_caps.json").read_text()) == {}
    assert b"keep_alert" in (a / "unified_detector.py").read_bytes()          # off touches settings only
    for _ in range(2):                                                         # full twice = same result
        assert lab.run("full")[0] == 0
        assert (a / "unified_detector.py").read_bytes() == lab.old
        assert (b / "unified_detector.py").read_bytes() == own
    assert not [f for c in (a, b) for f in os.listdir(c) if "capkit" in f]     # no temp files left
    assert lab.run("deploy", "--go")[0] == 0 and lab.run("full")[0] == 0       # deploy again, undo again
    assert (b / "unified_detector.py").read_bytes() == own


def test_no_other_file_is_touched(lab):
    """Saved images, state, logs, other code and the other workers' files stay byte for byte, dates included."""
    a = lab.local("w1")
    root = lab.path / "w1"
    for f in ("scripts/detection/results/entry_exit_detection/old.jpg", "scripts/detection/results/tcs_detections/x/old.jpg",
              "scripts/logs/db_spool/row.json", "scripts/detection/utils/db_client.py", "data/invigilator_state/s.json"):
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_bytes(os.urandom(200))
    mine = {"alert_cap.py", "alert_caps.json", "unified_detector.py"}
    snap = lambda: {str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*")
                    if p.is_file() and p.name not in mine}
    before = snap()
    for cmd in (["deploy", "--go"], ["off", "57"], ["off"], ["full"]):
        assert lab.run(*cmd)[0] == 0
        assert snap() == before and len(before) == 5
    assert (a / "unified_detector.py").read_bytes() == lab.old


def test_tool_has_no_delete_and_no_database():
    with open(os.path.join(OPS, "capkit.py")) as f:
        s = f.read()
    for word in ("rm -", "rmtree", "os.remove", "unlink", "rmi", "prune", "DELETE", "mysql", "docker restart", "docker stop", "kill"):
        assert word not in s, word


def test_full_straight_after_deploy_and_deploy_twice(lab):
    c = lab.local("w1")
    assert lab.run("deploy", "--go")[0] == 0 and lab.run("deploy", "--go")[0] == 0
    assert lab.run("full")[0] == 0
    assert (c / "unified_detector.py").read_bytes() == lab.old


def test_unreachable_worker_is_named_and_others_continue(lab):
    c = lab.local("w1")
    assert lab.run("deploy", "--go")[0] == 0
    lab.targets.append({"name": "dead", "kind": "ssh", "host": "alert-cap-test.invalid", "code": "/x", "caps": "/x/c", "jobs": "/x"})
    code, out = lab.run("off")
    assert code == 1 and "NOT REACHED" in lab.line(out, "dead") and "NOT DONE: dead" in out
    assert json.loads((c / "alert_caps.json").read_text()) == {}


def test_someone_elses_newer_file_is_never_overwritten(lab):
    c = lab.local("w1")
    assert lab.run("deploy", "--go")[0] == 0
    newer = (c / "unified_detector.py").read_bytes() + b"\n# later fix\n"
    (c / "unified_detector.py").write_bytes(newer)
    code, out = lab.run("full")
    assert code == 1 and "SKIPPED" in out
    assert (c / "unified_detector.py").read_bytes() == newer
    assert json.loads((c / "alert_caps.json").read_text()) == {}               # but the cap is off


def test_damaged_backup_is_not_installed(lab):
    c = lab.local("w1")
    assert lab.run("deploy", "--go")[0] == 0
    (lab.path / "kit/deployed/w1/unified_detector.py").write_bytes(b"rubbish")
    code, out = lab.run("full")
    assert code == 1 and "BACKUP DAMAGED" in out and b"keep_alert" in (c / "unified_detector.py").read_bytes()


def test_off_repairs_a_broken_settings_file_and_off_before_deploy(lab):
    c = lab.local("w1")
    assert lab.run("off")[0] == 0 and lab.run("full")[0] == 0 and not (c / "alert_caps.json").exists()
    (c / "alert_caps.json").write_text("{broken")
    assert lab.run("off", "54")[0] == 0 and json.loads((c / "alert_caps.json").read_text()) == {}


def test_only_one_worker_first(lab):
    a, b = lab.local("w1"), lab.local("w2")
    assert lab.run("deploy", "--go", "--only", "w2")[0] == 0
    assert os.listdir(a) == ["unified_detector.py"] and b"keep_alert" in (b / "unified_detector.py").read_bytes()
    assert lab.run("deploy", "--go", "--only", "w3")[0] == 2 and lab.run("deploy", "--go", "--only")[0] == 2
    assert lab.run("full")[0] == 0 and (b / "unified_detector.py").read_bytes() == lab.old


def test_unknown_detector_is_not_patched(lab):
    c = lab.local("w1", b"print('something else')\n")
    code, _ = lab.run("deploy", "--go")
    assert code == 1 and os.listdir(c) == ["unified_detector.py"]


def test_deploy_refuses_while_detection_runs(lab):
    c = lab.local("w1")
    (c / "pipeline").mkdir()
    (c / "pipeline/master_pipeline.py").write_text("import time; time.sleep(60)")
    p = subprocess.Popen([sys.executable, str(c / "pipeline/master_pipeline.py"), "--analytics", "x"])
    try:
        time.sleep(0.5)
        code, out = lab.run("deploy", "--go")
        assert code == 1 and "job(s) running" in out and os.listdir(c).count("alert_cap.py") == 0
        assert lab.run("off")[0] == 0                                           # rollback works meanwhile
    finally:
        p.kill()


def test_running_detector_follows_off_and_never_sees_half_a_file(lab):
    """A live process keeps asking for alerts while caps go on and off under it."""
    c = lab.local("w1")
    assert lab.run("deploy", "--go")[0] == 0
    p = subprocess.Popen([sys.executable, "-B", "-c", textwrap.dedent("""
        import alert_cap as a, logging, sys, time
        logging.basicConfig(level=logging.WARNING, stream=sys.stdout, format="%(message)s")
        a.RELOAD_S = 0
        end = time.time() + 6
        while time.time() < end:
            time.sleep(0.0005); a.keep_alert("54", "1", "entry_exit")
        a._counts.clear(); n = sum(a.keep_alert("54", "1", "entry_exit") for _ in range(100))
        print("LAST", n, flush=True)
        """)], cwd=c, stdout=subprocess.PIPE, text=True)
    for _ in range(4):
        assert lab.run("off")[0] == 0 and lab.run("deploy", "--go")[0] == 0
    assert lab.run("off")[0] == 0
    out = p.communicate(timeout=30)[0]
    assert "not usable" not in out and out.count("no caps") >= 1 and "LAST 100" in out, out


@pytest.mark.skipif(not os.environ.get("ALERT_CAP_TEST_IMAGE"), reason="ALERT_CAP_TEST_IMAGE not set")
def test_container_worker_with_image_and_recreate(lab):
    tag = "alertcaptest" + uuid.uuid4().hex[:8]
    d = lambda *a: subprocess.run(["docker", *a], capture_output=True, text=True, check=True).stdout.strip()
    data = lab.path / "data"
    data.mkdir()
    start = lambda: d("run", "-d", "--name", tag, "--network", "none", "--memory", "512m", "-v", f"{data}:/app/data",
                      "--entrypoint", "sleep", f"{tag}:latest", "600")
    try:
        (lab.path / "ud.py").write_bytes(lab.old)
        d("create", "--name", tag, "--network", "none", os.environ["ALERT_CAP_TEST_IMAGE"])
        (lab.path / "app/scripts/detection").mkdir(parents=True)
        (lab.path / "app/scripts/detection/unified_detector.py").write_bytes(lab.old)
        d("cp", str(lab.path / "app"), f"{tag}:/")
        first = d("commit", tag, f"{tag}:latest")
        d("rm", tag)
        start()
        lab.env["ALERT_CAP_IMAGE"] = tag
        lab.targets.append({"name": "box", "kind": "docker", "container": tag, "code": "/app/scripts/detection",
                            "caps": "/app/data/alert_caps.json", "image": True, "jobs": "/app/scripts/detection"})
        det = lambda: d("exec", tag, "cat", "/app/scripts/detection/unified_detector.py")
        assert lab.run("deploy", "--go", "--no-image")[0] == 0                   # files now, image later
        assert d("image", "inspect", "-f", "{{.Id}}", f"{tag}:latest") == first and "keep_alert" in det()
        assert lab.run("full")[0] == 0 and "keep_alert" not in det()
        assert lab.run("deploy", "--go", "--no-image")[0] == 0 and lab.run("deploy", "--go")[0] == 0
        assert json.loads((data / "alert_caps.json").read_text())["57"]["blind_spot"] == 20
        d("rm", "-f", tag), start()                                              # recreate: cap code and settings stay
        assert d("image", "inspect", "-f", "{{.Id}}", f"{tag}:pre_alert_cap_20261223") == first
        assert "keep_alert" in det() and "CAP ON" in lab.run("status")[1]
        assert lab.run("off")[0] == 0
        d("rm", "-f", tag), start()                                              # recreate after off: still off
        assert "cap off" in lab.run("status")[1]
        assert lab.run("full")[0] == 0 and "keep_alert" not in det()
        assert d("image", "inspect", "-f", "{{.Id}}", f"{tag}:latest") == first
        d("rm", "-f", tag), start()                                              # recreate after full: old code
        assert "keep_alert" not in det()
        d("stop", "-t", "0", tag)
        code, out = lab.run("off")
        assert code == 1 and "CONTAINER STOPPED" in out
    finally:
        subprocess.run(["docker", "rm", "-f", tag], capture_output=True)
        for t in (f"{tag}:latest", f"{tag}:alert_cap_20261223", f"{tag}:pre_alert_cap_20261223"):
            subprocess.run(["docker", "rmi", t], capture_output=True)
