# Alert cap: keep only a % of some alerts, per exam

`scripts/detection/alert_cap.py` decides, `unified_detector._save_and_report()` asks it before saving.
A dropped alert gets no image and no DB row, and cannot be recovered. Alerts saved earlier are never touched.

| Exam | Script | Keep |
|---|---|---|
| 54 SSC CHSLE | entry_exit | 20% |
| 54 SSC CHSLE | crowd_five | 20% |
| 54 SSC CHSLE | monitor_tamper | 10% |
| 54 SSC CHSLE | invigilator | 50% |
| 57 CCE | entry_exit | 20% |
| 57 CCE | blind_spot | 20% |
| 58 Municipal Accountant | blind_spot | 20% |

Everything else keeps 100%. The values are in `alert_caps.json` here; `deploy.sh --go` copies them to all workers.

## Rollback (safe during a shift, nothing is restarted)

    ./rollback.sh off         all caps off within ~60 s  <- use this if something is wrong
    ./rollback.sh off 57      only one exam
    ./rollback.sh full        off + old detector file and image back; the next jobs load the old code
    ./rollback.sh status      what each worker has (changes nothing)

It prints one line per worker and names every worker it could not do. Run it again for those; repeating is safe.
A worker whose detector file is not the one this kit deployed is skipped, not overwritten (its cap is still turned off).

## Deploy (after the last shift only; it refuses while detection runs)

    ./deploy.sh               dry run
    ./deploy.sh --go

- Each worker's own detector file is patched and first backed up in `/data/cctv_dev/repo_baks/alert_cap_20261223/deployed/<worker>/`.
- H200: settings go to `/app/data` (a host folder), and the container is saved as `:alert_cap_20261223` = `:latest`; the image before that is `:pre_alert_cap_20261223`.
- Main: the project folder IS the live code. Patching `unified_detector.py` here is a deploy: detection jobs started after it use the cap.
- A stopped container is reported and skipped. Deploy again after starting it.

## Tests

    venv/bin/python -m pytest tests/test_alert_cap.py -q
