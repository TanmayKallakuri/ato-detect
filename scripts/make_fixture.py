"""Generate a deterministic synthetic login dataset for development and tests.

Standard library only (no pandas/numpy) so it runs without the project venv.
The output mirrors the real RBA dataset schema and gives downstream feature
engineering genuine per-user history. The fixture is built to be realistically
*hard*: most logins sit on a stable per-user "home" profile, but a sizeable tail
of legit logins trip individual risk signals (real travel, a device upgrade, a
fat-fingered password, a night-owl hour, coffee-shop wifi), while account
takeovers range from obvious (foreign geo plus new device plus failures) to "low
and slow" (same country, a normal consumer browser, a successful login, one or
two subtle signals). The result: no single signal and no trivial combo perfectly
separates attacks from legit logins, so the evaluation produces honest,
differentiated numbers instead of a perfect 1.0.

Positives are spread across the whole timeline so a time-ordered train/test
split sees them in both halves.

Run from the repo root:

    python scripts/make_fixture.py
"""

from __future__ import annotations

import csv
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from ato_detect.config import FIXTURE_CSV, RAW_COLUMNS, SEED  # noqa: E402

N_USERS = 200
TARGET_ROWS = 5000
TIMELINE_DAYS = 60
TARGET_POSITIVES = 55

# All countries are drawn from geo.COUNTRY_CENTROIDS so every fixture country
# resolves to a centroid. Home countries lean toward common locales; the same
# pool also supplies legit "travel" and the foreign geo attackers use, so a
# foreign country alone never cleanly marks an attack.
HOME_COUNTRIES = [
    ("US", "California", "San Francisco"),
    ("US", "New York", "New York"),
    ("US", "Texas", "Austin"),
    ("GB", "England", "London"),
    ("DE", "Berlin", "Berlin"),
    ("FR", "Ile-de-France", "Paris"),
    ("CA", "Ontario", "Toronto"),
    ("AU", "New South Wales", "Sydney"),
    ("JP", "Tokyo", "Tokyo"),
    ("BR", "Sao Paulo", "Sao Paulo"),
    ("NL", "North Holland", "Amsterdam"),
    ("ES", "Madrid", "Madrid"),
    ("IT", "Lazio", "Rome"),
    ("SE", "Stockholm", "Stockholm"),
    ("IN", "Maharashtra", "Mumbai"),
]

# Plausible travel destinations a legit user might log in from. Overlaps the
# foreign-attack set on purpose.
TRAVEL_COUNTRIES = [
    ("MX", "Mexico City", "Mexico City"),
    ("PT", "Lisbon", "Lisbon"),
    ("IE", "Leinster", "Dublin"),
    ("SG", "Singapore", "Singapore"),
    ("CH", "Zurich", "Zurich"),
    ("PL", "Mazovia", "Warsaw"),
    ("TH", "Bangkok", "Bangkok"),
    ("ZA", "Gauteng", "Johannesburg"),
    ("TR", "Istanbul", "Istanbul"),
    ("KR", "Seoul", "Seoul"),
]

# Countries attackers may originate from. Includes both far-away locales and
# some that also appear as legit homes/travel, so country is a weak signal.
ATTACK_COUNTRIES = [
    ("RU", "Moscow", "Moscow"),
    ("CN", "Beijing", "Beijing"),
    ("NG", "Lagos", "Lagos"),
    ("UA", "Kyiv", "Kyiv"),
    ("VN", "Hanoi", "Hanoi"),
    ("ID", "Jakarta", "Jakarta"),
    ("BD", "Dhaka", "Dhaka"),
    ("TR", "Istanbul", "Istanbul"),
    ("MX", "Mexico City", "Mexico City"),
    ("SG", "Singapore", "Singapore"),
]

DEVICE_TYPES = ["desktop", "mobile", "tablet"]
OS_VERSIONS = [
    "Windows 10",
    "Windows 11",
    "Mac OS X 14.4",
    "Android 13",
    "Android 14",
    "iOS 17.4",
    "Ubuntu 22.04",
]
BROWSERS = [
    "Chrome 124.0.0",
    "Firefox 125.0",
    "Safari 17.4",
    "Edge 124.0.0",
    "Opera 109.0",
    "Samsung Internet 24.0",
]

# Consumer browser/device user-agent strings keyed by browser. Both legit users
# and attackers draw from this same pool, so a user agent never tells the two
# classes apart on its own.
USER_AGENTS = {
    "Chrome 124.0.0": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Firefox 125.0": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:125.0) "
    "Gecko/20100101 Firefox/125.0",
    "Safari 17.4": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.4 Safari/605.1.15",
    "Edge 124.0.0": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36 Edg/124.0.0.0",
    "Opera 109.0": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36 OPR/109.0.0.0",
    "Samsung Internet 24.0": "Mozilla/5.0 (Linux; Android 14; SM-S918B) AppleWebKit/537.36 "
    "(KHTML, like Gecko) SamsungBrowser/24.0 Chrome/117.0.0.0 Mobile Safari/537.36",
}

# An automation-style user agent. It appears on a few attacks but also on a few
# legit logins (a power user's script / health check), so it is not a perfect
# separator on its own.
AUTOMATION_USER_AGENT = "Mozilla/5.0 (compatible; httpclient/5.3)"


def build_user_profiles(rng: random.Random) -> list[dict]:
    """Create a stable home profile plus realistic alternates for each user."""
    profiles = []
    for uid in range(N_USERS):
        country, region, city = rng.choice(HOME_COUNTRIES)
        browser = rng.choice(BROWSERS)
        device = rng.choice(DEVICE_TYPES)
        os_name = rng.choice(OS_VERSIONS)
        # A user's "second" everyday context: a phone alongside a laptop, a work
        # ASN alongside home, etc. Legit secondary logins draw from these, so a
        # single new-device / new-asn signal is common among negatives.
        alt_browser = rng.choice([b for b in BROWSERS if b != browser])
        alt_device = rng.choice([d for d in DEVICE_TYPES if d != device])
        alt_os = rng.choice([o for o in OS_VERSIONS if o != os_name])
        profiles.append(
            {
                "user_id": 100000 + uid,
                "country": country,
                "region": region,
                "city": city,
                "asn": rng.randint(1000, 60000),
                "alt_asn": rng.randint(1000, 60000),
                "device": device,
                "alt_device": alt_device,
                "os": os_name,
                "alt_os": alt_os,
                "browser": browser,
                "alt_browser": alt_browser,
                "ip_prefix": f"{rng.randint(11, 223)}.{rng.randint(0, 255)}",
                "active_hour": rng.randint(7, 21),
                # A "rtt baseline" so legit logins have natural per-user RTT
                # variance and rtt_zscore is not a clean separator.
                "rtt_base": rng.randint(40, 220),
                "rtt_spread": rng.randint(15, 80),
                # The travel country this user occasionally visits.
                "travel": rng.choice(TRAVEL_COUNTRIES),
            }
        )
    return profiles


def home_ip(profile: dict, rng: random.Random) -> str:
    """A within-home-network IP for a user (stable prefix, variable host)."""
    return f"{profile['ip_prefix']}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"


def foreign_ip(rng: random.Random) -> str:
    """A clearly out-of-network IP for a travel or takeover event."""
    return ".".join(str(rng.randint(1, 254)) for _ in range(4))


def fmt_ts(ts: datetime) -> str:
    """Format a timestamp as 'YYYY-MM-DD HH:MM:SS.fff'."""
    return ts.strftime("%Y-%m-%d %H:%M:%S.") + f"{ts.microsecond // 1000:03d}"


def _legit_rtt(profile: dict, rng: random.Random) -> str:
    """A round-trip time around the user's baseline, occasionally blank/high."""
    if rng.random() < 0.04:
        return ""
    base = profile["rtt_base"]
    spread = profile["rtt_spread"]
    # Mostly near baseline, with an occasional naturally-slow link so a high RTT
    # alone does not mark an attack.
    if rng.random() < 0.08:
        value = base + rng.randint(spread, spread * 5 + 300)
    else:
        value = base + rng.randint(-spread, spread)
    return f"{max(5, value)}"


def make_normal_row(profile: dict, ts: datetime, rng: random.Random) -> dict:
    """A legit login: usually clean, but a large tail trips one risk signal.

    Each call independently decides whether this login is "clean" or carries a
    single realistic anomaly (travel, a device/OS/browser upgrade, a new ASN, a
    fat-finger fail). Spreading one anomaly at a time across many users is what
    populates the negative class throughout the same feature space as attacks.
    """
    country = profile["country"]
    region = profile["region"]
    city = profile["city"]
    asn = profile["asn"]
    device = profile["device"]
    os_name = profile["os"]
    browser = profile["browser"]
    ip = home_ip(profile, rng)
    failed = rng.random() < 0.05
    is_attack_ip = rng.random() < 0.01  # shared/NAT/flagged-but-legit address

    user_agent = USER_AGENTS[browser]
    roll = rng.random()
    if roll < 0.10:
        # Real travel: foreign country + foreign IP, everything else familiar.
        country, region, city = profile["travel"]
        ip = foreign_ip(rng)
        if rng.random() < 0.5:
            asn = profile["alt_asn"]
    elif roll < 0.22:
        # Switched network: a second ASN (mobile data, office, coffee-shop VPN).
        asn = profile["alt_asn"]
    elif roll < 0.32:
        # A second everyday device (phone vs laptop), with its own OS.
        device = profile["alt_device"]
        os_name = profile["alt_os"]
    elif roll < 0.40:
        # A browser change (update channel, alternate browser).
        browser = profile["alt_browser"]
        user_agent = USER_AGENTS[browser]
    elif roll < 0.43:
        # Rare power-user automation from home -- the same UA a few attacks use.
        user_agent = AUTOMATION_USER_AGENT

    return {
        "Login Timestamp": fmt_ts(ts),
        "User ID": profile["user_id"],
        "Round-Trip Time [ms]": _legit_rtt(profile, rng),
        "IP Address": ip,
        "Country": country,
        "Region": region,
        "City": city,
        "ASN": asn,
        "User Agent String": user_agent,
        "OS Name and Version": os_name,
        "Browser Name and Version": browser,
        "Device Type": device,
        "Login Successful": "False" if failed else "True",
        "Is Attack IP": "True" if is_attack_ip else "False",
        "Is Account Takeover": "False",
    }


def make_attack_row(profile: dict, ts: datetime, rng: random.Random) -> dict:
    """A takeover login spanning the obvious-to-subtle spectrum.

    ``obvious`` attacks stack signals (foreign geo, new device, new ASN, failed
    attempts); ``subtle`` attacks (low-and-slow) keep the victim's country, use a
    normal consumer browser, succeed, and flip only one or two signals. The mix
    is what keeps any single signal -- including Is Attack IP -- an imperfect
    discriminator.
    """
    severity = rng.random()
    obvious = severity < 0.45

    country = profile["country"]
    region = profile["region"]
    city = profile["city"]
    asn = profile["asn"]
    device = profile["device"]
    os_name = profile["os"]
    browser = profile["browser"]

    if obvious:
        # Stack several tells, but not necessarily all of them.
        country, region, city = rng.choice(ATTACK_COUNTRIES)
        asn = profile["alt_asn"] if rng.random() < 0.2 else rng.randint(60001, 99999)
        if rng.random() < 0.8:
            device = profile["alt_device"]
        if rng.random() < 0.8:
            os_name = profile["alt_os"]
        if rng.random() < 0.7:
            browser = profile["alt_browser"]
        failed = rng.random() < 0.55
        is_attack_ip = rng.random() < 0.8
        ip = foreign_ip(rng)
        rtt = f"{rng.randint(180, 950)}"
    else:
        # Low and slow: residential proxy / local attacker. Pick one or two
        # subtle deviations and otherwise blend in. "odd_hour" relies on the
        # timestamp alone (see attack_ts) and changes no other field.
        knobs = ["asn", "odd_hour", "device", "near_country"]
        chosen = rng.sample(knobs, k=rng.choice([1, 1, 2]))
        if "asn" in chosen:
            asn = rng.randint(60001, 99999) if rng.random() < 0.5 else profile["alt_asn"]
        if "device" in chosen:
            device = profile["alt_device"]
            os_name = profile["alt_os"]
        if "near_country" in chosen:
            country, region, city = profile["travel"]
        failed = rng.random() < 0.12
        is_attack_ip = rng.random() < 0.35
        # Same home network sometimes (proxy through the victim's ISP range).
        ip = home_ip(profile, rng) if rng.random() < 0.4 else foreign_ip(rng)
        spread = profile["rtt_spread"]
        rtt = f"{profile['rtt_base'] + rng.randint(-spread, spread + 120)}"

    # Most attackers use an ordinary consumer browser UA from the shared pool;
    # only a minority use the automation UA.
    if rng.random() < 0.15:
        user_agent = AUTOMATION_USER_AGENT
    else:
        user_agent = USER_AGENTS[browser]

    return {
        "Login Timestamp": fmt_ts(ts),
        "User ID": profile["user_id"],
        "Round-Trip Time [ms]": rtt,
        "IP Address": ip,
        "Country": country,
        "Region": region,
        "City": city,
        "ASN": asn,
        "User Agent String": user_agent,
        "OS Name and Version": os_name,
        "Browser Name and Version": browser,
        "Device Type": device,
        "Login Successful": "False" if failed else "True",
        "Is Attack IP": "True" if is_attack_ip else "False",
        "Is Account Takeover": "True",
    }


def normal_ts(start: datetime, rng: random.Random, active_hour: int) -> datetime:
    """A timestamp biased toward the user's active hour, with a night-owl tail."""
    day = rng.randint(0, TIMELINE_DAYS - 1)
    roll = rng.random()
    if roll < 0.75:
        hour = max(0, min(23, active_hour + rng.randint(-2, 2)))
    elif roll < 0.88:
        # Night-owl / shift-worker off-hours that trip is_unusual_hour_for_user.
        hour = rng.choice([0, 1, 2, 3, 4, 5, 23])
    else:
        hour = rng.randint(0, 23)
    return start + timedelta(
        days=day,
        hours=hour,
        minutes=rng.randint(0, 59),
        seconds=rng.randint(0, 59),
        milliseconds=rng.randint(0, 999),
    )


def attack_ts(start: datetime, rng: random.Random, profile: dict, obvious_hint: bool) -> datetime:
    """A takeover timestamp; obvious attacks skew to odd hours, subtle ones blend."""
    day = rng.randint(0, TIMELINE_DAYS - 1)
    if obvious_hint or rng.random() < 0.4:
        hour = rng.choice([0, 1, 2, 3, 4, 5, 23])
    else:
        hour = max(0, min(23, profile["active_hour"] + rng.randint(-3, 3)))
    return start + timedelta(
        days=day,
        hours=hour,
        minutes=rng.randint(0, 59),
        seconds=rng.randint(0, 59),
        milliseconds=rng.randint(0, 999),
    )


def generate_rows() -> list[dict]:
    """Generate the full set of synthetic login rows, sorted by timestamp."""
    rng = random.Random(SEED)
    profiles = build_user_profiles(rng)
    start = datetime(2024, 3, 1, 0, 0, 0)

    rows: list[dict] = []

    # Each user gets a variable number of normal logins. The +1 keeps the
    # total near TARGET_ROWS given the symmetric jitter below.
    per_user = max(1, (TARGET_ROWS - TARGET_POSITIVES) // N_USERS + 1)
    for profile in profiles:
        count = max(2, per_user + rng.randint(-5, 5))
        for _ in range(count):
            ts = normal_ts(start, rng, profile["active_hour"])
            rows.append(make_normal_row(profile, ts, rng))

    # Attach takeover events to a random set of users. Each attack lands after
    # the victim has built a home profile (we never make an attack a user's
    # first-ever login) and is spread across the timeline so a later
    # time-ordered split sees positives in both halves.
    attack_users = rng.sample(profiles, TARGET_POSITIVES)
    for profile in attack_users:
        obvious_hint = rng.random() < 0.45
        ts = attack_ts(start, rng, profile, obvious_hint)
        rows.append(make_attack_row(profile, ts, rng))

    rows.sort(key=lambda r: r["Login Timestamp"])
    for i, row in enumerate(rows):
        row["index"] = i
    return rows


def write_fixture(rows: list[dict], path: Path) -> None:
    """Write rows to ``path`` using the exact RAW_COLUMNS order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=RAW_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    rows = generate_rows()
    write_fixture(rows, FIXTURE_CSV)
    positives = sum(1 for r in rows if r["Is Account Takeover"] == "True")
    rate = positives / len(rows) if rows else 0.0
    half = len(rows) // 2
    early = sum(1 for r in rows[:half] if r["Is Account Takeover"] == "True")
    late = positives - early
    print(f"Wrote {len(rows)} rows to {FIXTURE_CSV}")
    print(f"Positives (Is Account Takeover=True): {positives} ({rate:.2%})")
    print(f"Positives in early half: {early}, late half: {late}")


if __name__ == "__main__":
    main()
