# Threat Model

This document frames the ATO Detection Engine as an abuse-detection signal: what
abuse it is meant to catch, what assumptions it makes about the attacker, how its
signals map to attack patterns, and — just as importantly — what it does not
defend against. It is written for a Trust & Safety / abuse-detection reviewer.

## The threat: account takeover

Account takeover (ATO) is an attacker operating a legitimate user's account
against that user's interest. The common paths in:

- **Credential stuffing** — replaying username/password pairs leaked from other
  breaches, at scale, against many accounts.
- **Password spraying** — a few common passwords tried across many accounts to
  stay under per-account lockout thresholds.
- **Phishing / credential theft** — the user is tricked into handing over a valid
  password (or session), which the attacker then uses directly.
- **Session and device anomalies** — a hijacked session or a sign-in from
  attacker-controlled hardware in an attacker location, betraying that the person
  behind the login is not the account owner.

## Attacker assumptions

- **The attacker has valid credentials.** This is the central assumption. The
  password gate has already passed. This system is **post-authentication risk
  scoring**, not a password check — it scores how anomalous an *authenticated*
  login looks against the user's own history.
- **The attacker may hide their network identity** with proxies, VPNs, or
  residential-IP services, so IP reputation alone is unreliable.
- **The attacker may be loud or quiet.** Two ends of a spectrum:
  - *Smash-and-grab:* obvious new country, new device, off-hours, failed attempts
    before success. Easy to score high.
  - *Low and slow:* a local proxy in the victim's region, a normal-looking
    device, one careful login. Only subtle signals fire, if any.

## Signal-to-attack mapping

Each engineered signal is evidence for one or more attack patterns. No single
signal is conclusive; the scorers combine them.

| Engineered signal(s)                                   | Attack pattern it helps catch                                       |
|--------------------------------------------------------|---------------------------------------------------------------------|
| `impossible_travel` + `new_country_for_user`           | Stolen credentials used from afar, or a proxy hop to another region |
| `failed_login` bursts + `new_asn_for_user`             | Credential stuffing / spraying from attacker infrastructure         |
| `new_device_type_for_user` / `new_os_for_user` / `new_browser_for_user` | Session hijack or sign-in from attacker hardware    |
| `is_unusual_hour_for_user` + `rtt_zscore` anomaly      | Off-pattern access — wrong time of day, wrong network latency        |
| `is_first_login` (cold start)                          | Account-creation abuse, or a genuine new victim device with no history to compare against |
| `logins_last_1h` / `logins_last_24h` (velocity)        | Automated / scripted access bursts against the account              |

The cold-start row deserves a note: a first login has no prior history, so every
"new" signal is true by definition and the login can read as high risk on its
own. That is the correct conservative posture for a takeover detector, but it
means a brand-new legitimate user looks similar to abuse — which is why this
signal feeds review or step-up auth rather than an automatic block.

## What this system does NOT defend against

- **Malware on the legitimate device.** If the attacker rides the victim's own
  device, the device, OS, browser, network, and location all look normal. Nothing
  here fires.
- **Real-time phishing / reverse proxies** that perfectly mirror the victim's
  device and location. If the login is indistinguishable from the victim's, there
  is no anomaly to detect.
- **Insider abuse.** A legitimate user misusing their own legitimate access
  produces no anomaly signal.
- **Attacks that look exactly like normal behavior.** A patient attacker who
  matches the victim's region, device, and timing leaves nothing for behavioral
  signals to catch.
- **Anything upstream of login.** This system assumes the authentication system,
  MFA, and password storage exist and work. It does not protect them; it consumes
  the login *after* they have run.

## How it fits a defense

This is a **detection-and-scoring signal**, not a standalone block. Its output is
a risk score, a band, and a list of reasons. In a real deployment that output
feeds:

- **Step-up authentication** (MFA challenge, email confirmation) on
  medium/high-risk logins, and
- **Analyst review** queues, prioritized by score, with the `reasons` list as the
  starting point for triage.

The threshold that separates "let through", "step up", and "review" is a policy
choice, not a fixed property of the model — it is tuned against the alert volume
the team can actually handle (see the threshold-sweep table in the README).
