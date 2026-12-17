"""PRO4 cloud scanner, live mode.

Started by GitHub Actions (see .github/workflows/scan.yml).
  * During the session (Mon-Fri 05:55-17:10 New York) it stays running and checks every minute:
    the hourly close right after it happens, and open trades / 4h fade orders every 3 minutes.
    GitHub stops a job after 6 hours, so it hands over to the next queued run after about 5.5 hours.
  * Outside the session, or when another copy is already live, it does one scan (or nothing) and exits.
v4.6: live all trading week (Sun 17:55 - Fri 17:10 NY) for the GBP/JPY overnight strategy; open trades are followed
every 3 minutes by day and every 10 minutes overnight.
Results are pushed to the repo right away when something happens, else every 8 minutes
(GitHub Pages rebuilds the phone page on each push and allows about 10 builds an hour).
"""
import datetime, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import scan  # noqa: E402

FOLLOW_EVERY = 3          # minutes between checks of open trades and fade orders (day session)
FOLLOW_NIGHT = 10         # overnight (17:10-05:55 NY): open trades every 10 minutes, to save data credits
PUSH_EVERY = 8 * 60       # seconds between routine saves to the repo
MAX_RUN = 5.5 * 3600      # hand over before GitHub's 6-hour job limit
STATUS = os.path.join(ROOT, "docs", "data", "status.json")


def ny_now():
    return datetime.datetime.now(scan.NY)


def in_session(d=None):
    """Live all trading week: Sunday 17:55 NY to Friday 17:10 NY (v4.6 adds GBP/JPY overnight)."""
    d = d or ny_now()
    m, wd = d.hour * 60 + d.minute, d.weekday()          # Monday = 0 ... Sunday = 6
    if wd == 5: return False                              # Saturday
    if wd == 6: return m >= 17 * 60 + 55                  # Sunday evening open
    if wd == 4: return m < 17 * 60 + 10                   # Friday until the close
    return True


def day_session(d=None):
    d = d or ny_now()
    m = d.hour * 60 + d.minute
    return d.weekday() < 5 and 5 * 60 + 55 <= m < 17 * 60 + 10


def sh(*cmd):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)


def save(msg):
    sh("git", "add", "docs/data")
    if sh("git", "diff", "--cached", "--quiet").returncode == 0:
        return
    sh("git", "commit", "-q", "-m", msg)
    for _ in range(3):   # someone may have uploaded files meanwhile: keep their files, keep our data
        sh("git", "pull", "-q", "--rebase", "-X", "theirs")
        if sh("git", "push", "-q").returncode == 0:
            return
        time.sleep(5)
    print("push failed; will retry with the next save")


def mark_live(until_min):
    try:
        st = {}
        if os.path.exists(STATUS):
            with open(STATUS) as f: st = json.load(f)
        os.makedirs(os.path.dirname(STATUS), exist_ok=True)
        st["live"] = {"until": until_min, "follow_every": FOLLOW_EVERY}
        with open(STATUS, "w") as f: json.dump(st, f)
    except Exception as e:
        print("could not mark live:", e)


def live_elsewhere():
    """True when another copy is in live mode (its mark is renewed at every save)."""
    try:
        with open(STATUS) as f: st = json.load(f)
        return st.get("live", {}).get("until", 0) >= scan.now_ny_minutes()
    except Exception:
        return False


calls = []
def fetch(pair):
    """Twelve Data free plan: 8 requests a minute. Keep to 7."""
    now = time.time()
    calls[:] = [c for c in calls if now - c < 61]
    if len(calls) >= 7:
        time.sleep(max(0, 61 - (now - calls[0])))
    calls.append(time.time())
    return scan.fetch_m5(pair, os.environ.get("TWELVE_DATA_KEY", ""))


def stamp():
    return datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%MZ")


def hand_over():
    """Start the next copy right away (GitHub lets a workflow start itself with workflow_dispatch)."""
    repo, token = os.environ.get("GITHUB_REPOSITORY"), os.environ.get("GITHUB_TOKEN")
    if not (repo and token) or not in_session():
        return
    import urllib.request
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/actions/workflows/scan.yml/dispatches",
                                 data=json.dumps({"ref": "main", "inputs": {"handover": "1"}}).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"})
    try:
        urllib.request.urlopen(req, timeout=20); print("handed over to a new run")
    except Exception as e:
        print("hand-over failed (the 15-minute schedule will start the next one):", e)


def main():
    start, manual = time.time(), os.environ.get("FORCE_SCAN") == "1"
    sh("git", "pull", "-q", "--rebase", "-X", "theirs")
    if live_elsewhere():
        print("A live copy is already checking every minute; nothing to do.")
        return
    if not in_session():
        if manual: scan.run(fetch=fetch); save(f"scan {stamp()}")   # weekend: only when you press Scan now
        else: print("Market closed (weekend): nothing to do.")
        return
    print("Live mode: checking every minute (open trades every 3 min by day, 10 min overnight)")
    mark_live(scan.now_ny_minutes() + PUSH_EVERY / 60 + 3); save(f"live start {stamp()}")   # claim it, so no second copy starts
    last_push = 0
    while in_session() and time.time() - start < MAX_RUN:
        log = scan.run(fetch=fetch, follow_every=0 if manual else (FOLLOW_EVERY if day_session() else FOLLOW_NIGHT))
        manual = False; os.environ.pop("FORCE_SCAN", None)
        mark_live(scan.now_ny_minutes() + PUSH_EVERY / 60 + 3)   # still valid until after the next save
        if log or time.time() - last_push >= PUSH_EVERY:
            save(f"scan {stamp()}" + (" (event)" if log else "")); last_push = time.time()
        t = time.time()                       # next run 20 s after the next minute starts (bars are final by then)
        time.sleep(max(5, 60 - (t % 60) + 20))
    try:                                      # clear the live mark so the next copy (queued) starts at once
        with open(STATUS) as f: st = json.load(f)
        st.pop("live", None)
        with open(STATUS, "w") as f: json.dump(st, f)
    except Exception:
        pass
    save(f"scan {stamp()} (hand-over)")
    hand_over()


if __name__ == "__main__":
    main()
