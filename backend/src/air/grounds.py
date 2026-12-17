"""Clear Air Window: compare a few nearby places (e.g. cricket grounds) and decide when to send an alert.

The hard part is comparing places whose data is not equally good: one ground may have a station next door that
reported 20 minutes ago, another only a CAMS model value for a ~45 km grid cell. So every ground gets an AQI *range*
(how far the number could plausibly be off, given where it came from), and we only call one ground better than
another when the ranges don't overlap. Otherwise the answer is "too close to call" and we say why.

Uncertainty margins (relative, on the CPCB-style AQI). Heuristics, documented so they can be tightened as the live
validation log (ReadingsTable, see infra/functions/watcher) grows:
- fresh station <= 25 km, < 3 h old .......... +/-15 %  (hourly PM is noisy; WAQI values are unvalidated)
- far or stale station used anyway ........... +/-30 %
- CAMS model (scaled x1.25) .................. +/-35 %  (CAMS missed ~2/3 of Very Poor/Severe days in our
                                                         2023-24 Delhi/Patna validation, ml/RESULTS.md section 2)
Pure functions only: the network calls go through `air_fn` (air.combine.air_for by default) so tests can fake them.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

from cpcb_aqi import aqi_category

from air import combine, waqi

MAX_GROUNDS = 4
MARGIN = {"station": 0.15, "station_weak": 0.30, "model": 0.35}
OUTDOOR_RANK = {"yes": 0, "limit": 1, "no": 2}
# Two modelled grounds closer than this almost certainly read the same CAMS grid cell.
SAME_CELL_KM = 20.0
# Alerting
MIN_ALERT_GAP = timedelta(hours=2)


def validate_grounds(grounds) -> list[dict]:
    """-> cleaned [{name, lat, lon}] or ValueError. 1..MAX_GROUNDS grounds, unique names."""
    if not isinstance(grounds, list) or not 1 <= len(grounds) <= MAX_GROUNDS:
        raise ValueError(f"grounds must be a list of 1 to {MAX_GROUNDS} places")
    out, seen = [], set()
    for i, g in enumerate(grounds):
        if not isinstance(g, dict):
            raise ValueError("each ground must be an object with name, lat and lon")
        name = str(g.get("name") or f"Ground {i + 1}").strip()[:40] or f"Ground {i + 1}"
        try:
            lat, lon = float(g["lat"]), float(g["lon"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"{name}: lat and lon must be numbers")
        if not (-90 <= lat <= 90 and -180 <= lon <= 180) or math.isnan(lat) or math.isnan(lon):
            raise ValueError(f"{name}: lat must be in [-90, 90] and lon in [-180, 180]")
        if name.lower() in seen:
            raise ValueError(f"duplicate ground name {name!r}")
        seen.add(name.lower())
        out.append({"name": name, "lat": round(lat, 5), "lon": round(lon, 5)})
    return out


def margin_for(air: dict, station: dict | None) -> tuple[str, float]:
    """-> (data_kind, relative margin) for one ground's chosen reading."""
    if air["used"] == "measured":
        if station and station.get("usable"):
            return "station", MARGIN["station"]
        return "station_weak", MARGIN["station_weak"]
    return "model", MARGIN["model"]


def _age_text(minutes: int | None) -> str:
    if minutes is None:
        return "last report unknown"
    if minutes < 60:
        return f"reported {minutes} min ago"
    if minutes < 48 * 60:
        return f"reported {round(minutes / 60)} h ago"
    return f"reported {round(minutes / 1440)} days ago"


def source_line(air: dict, station: dict | None) -> str:
    """One plain line on where this ground's number comes from and how old it is."""
    if air["used"] == "measured":
        m = air["measured"]
        return f"Station {m['station']}, {m['dist_km']} km away, {_age_text(station and station.get('age_min'))}"
    model = "CAMS model (~45 km grid)"
    if station is None:
        return f"{model}; no official station known nearby"
    if station["kind"] == "silent" and station.get("updated_at") is None:
        return f"{model}; nearest station {station['name']} ({station['dist_km']} km) isn't reporting"
    return f"{model}; nearest station {station['name']} ({station['dist_km']} km) {_age_text(station.get('age_min'))}"


def summarise(ground: dict, out: dict) -> dict:
    """air_for output for one ground -> compact comparison row."""
    air, station, dec = out["air"], out.get("station"), out["decision"]
    aqi = air["aqi_cpcb"]
    kind, rel = margin_for(air, station)
    return {
        "name": ground["name"], "lat": ground["lat"], "lon": ground["lon"],
        "aqi": aqi, "aqi_low": max(round(aqi * (1 - rel)), 0), "aqi_high": round(aqi * (1 + rel)),
        "category": aqi_category(aqi), "band": air["band"],
        "used": air["used"], "data": kind, "confidence": air["confidence"],
        "confidence_reason": air["confidence_reason"],
        "station": station, "source_line": source_line(air, station),
        "modelled_pm25": (air.get("modelled") or {}).get("pm25"),
        "measured": air.get("measured"), "modelled": air.get("modelled"),
        "decision": dec,
        "forecast_today": out.get("forecast_today", []),
        "forecast_tomorrow": out.get("forecast_tomorrow", []),
        "caveat": (out.get("caveats") or [None])[0],
    }


def _sort_key(row: dict):
    d = row["decision"]
    window = (d.get("best_window") or {}).get("start") or "9999"
    return (0 if d["for"] == "today" else 1, OUTDOOR_RANK[d["outdoor"]], window, row["aqi"], row["aqi_high"])


def _same_cell(a: dict, b: dict) -> bool:
    return (a["used"] == b["used"] == "modelled" and a["modelled_pm25"] == b["modelled_pm25"]
            and waqi.haversine_km(a["lat"], a["lon"], b["lat"], b["lon"]) <= SAME_CELL_KM)


def verdict(rows: list[dict]) -> dict:
    """Pick the best ground and say how sure we are that it's actually better than the runner-up."""
    if not rows:
        return {"best": None, "kind": "none", "text": "No grounds to compare."}
    ranked = sorted(rows, key=_sort_key)
    best = ranked[0]
    win = (best["decision"].get("best_window") or None)
    when = ""
    if win:
        when = f" {win['start'][11:16]}-{win['end'][11:16]} {best['decision']['for']}"
    if len(ranked) == 1:
        return {"best": best["name"], "kind": "single", "text": f"{best['name']}: {best['category']} (AQI {best['aqi']}).{when}".strip()}
    second = ranked[1]
    if _same_cell(best, second):
        return {"best": None, "kind": "same_cell",
                "text": (f"{best['name']} and {second['name']} fall in the same CAMS model cell, so the data can't tell "
                         "them apart. Pick on other grounds (shade, traffic, a nearby smoke source).")}
    if OUTDOOR_RANK[best["decision"]["outdoor"]] < OUTDOOR_RANK[second["decision"]["outdoor"]] \
            or best["aqi_high"] < second["aqi_low"]:
        lead = f"{best['name']} looks clearly better"
        if win and best["decision"]["outdoor"] == "yes":
            lead += f": clear-air window{when}"
        return {"best": best["name"], "kind": "clear", "text": f"{lead} (AQI {best['aqi']} vs {second['aqi']})."}
    weaker = second if second["data"] != "station" else best
    why = ("one of them only has a model estimate" if weaker["data"] == "model"
           else "the readings overlap within their error margins")
    return {"best": best["name"], "kind": "close",
            "text": (f"Too close to call: {best['name']} (AQI {best['aqi_low']}-{best['aqi_high']}) vs "
                     f"{second['name']} ({second['aqi_low']}-{second['aqi_high']}); {why}. "
                     f"{best['name']} is slightly ahead.")}


def compare_grounds(grounds: list[dict], profile: str, token: str | None, now: datetime | None = None,
                    air_fn=None, workers: int = MAX_GROUNDS) -> dict:
    """Run air_for for each ground in parallel and compare. A failing ground is reported, not fatal."""
    if profile not in combine.PROFILE_WINDOWS:
        raise ValueError(f"unknown profile {profile!r}; choose from {sorted(combine.PROFILE_WINDOWS)}")
    grounds = validate_grounds(grounds)
    now = now or datetime.now().astimezone()
    air_fn = air_fn or (lambda lat, lon: combine.air_for(lat, lon, token, now=now, profile=profile))

    def one(g):
        try:
            return summarise(g, air_fn(g["lat"], g["lon"])), None
        except Exception as e:  # one bad ground shouldn't sink the comparison
            return None, {"name": g["name"], "error": f"{type(e).__name__}: {e}"}

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(grounds)))) as pool:
        results = list(pool.map(one, grounds))
    rows = [r for r, _ in results if r]
    failed = [f for _, f in results if f]
    v = verdict(rows)
    return {"profile": profile, "generated_at": now.isoformat(), "grounds": sorted(rows, key=_sort_key),
            "failed": failed, "verdict": v}


# --- alerts -------------------------------------------------------------------------------------------------


def signature(comparison: dict) -> str:
    """What the user would care about changing: best ground, its outdoor call and window start."""
    v = comparison["verdict"]
    rows = {r["name"]: r for r in comparison["grounds"]}
    best = rows.get(v.get("best") or "")
    if best is None:
        return f"{v['kind']}|-"
    win = (best["decision"].get("best_window") or {}).get("start", "-")
    return f"{v['kind']}|{best['name']}|{best['decision']['outdoor']}|{win}"


def alert_decision(comparison: dict, last_signature: str | None, last_alert_at: str | None,
                   now: datetime) -> tuple[bool, str]:
    """-> (send?, reason). When to alert, given patchy data:

    - a clear-air window ("yes" slot) appears for the best ground that we haven't told them about -> send;
    - the window we told them about is gone (best ground now limit/no) -> send at once (they may be heading out);
    - same signature as last time, or a "too close to call"/same-cell result -> stay quiet (no flip-flop spam);
    - everything except "window lost" waits at least MIN_ALERT_GAP after the previous alert, so a window that
      flickers on and off between hourly CAMS/station updates doesn't send an email every hour.
    """
    sig = signature(comparison)
    if sig == last_signature:
        return False, "unchanged"
    v = comparison["verdict"]
    rows = {r["name"]: r for r in comparison["grounds"]}
    best = rows.get(v.get("best") or "")
    parts = (last_signature or "").split("|")
    had_window = len(parts) == 4 and parts[2] == "yes" and parts[3] != "-"
    if had_window and (best is None or best["decision"]["outdoor"] != "yes"):
        return True, "window_lost"
    if v["kind"] in ("close", "same_cell", "none"):
        return False, "not_decisive"
    if last_alert_at and now - datetime.fromisoformat(last_alert_at) < MIN_ALERT_GAP:
        return False, "rate_limited"
    if best and best["decision"]["outdoor"] == "yes" and best["decision"].get("best_window"):
        return True, "window_opened"
    return True, "changed"


def alert_text(watch_name: str, comparison: dict, reason: str) -> tuple[str, str]:
    """-> (subject <= 100 chars, plain-text body) for the SNS email."""
    v = comparison["verdict"]
    head = {"window_opened": "Clear-air window", "window_lost": "Window closed", "changed": "Air update"}.get(reason, "Air update")
    subject = f"{head}: {watch_name}"[:100]
    lines = [v["text"], ""]
    for r in comparison["grounds"]:
        d = r["decision"]
        win = d.get("best_window")
        w = f", best {win['start'][11:16]}-{win['end'][11:16]} {d['for']}" if win else f", no clear window {d['for']}"
        lines.append(f"- {r['name']}: AQI {r['aqi']} {r['category']} (range {r['aqi_low']}-{r['aqi_high']}), "
                     f"outdoor {d['outdoor']}{w}.")
        lines.append(f"  {r['source_line']}.")
    if reason == "window_lost":
        lines += ["", "The window we sent earlier is no longer clear. Consider moving practice indoors or later."]
    lines += ["", "CPCB-style AQI from hourly PM2.5/PM10, not the official 24-h AQI. Data: WAQI stations, CAMS via Open-Meteo.",
              "Sent by HazeBusters (Winter Hacks). Use the unsubscribe link below to stop these emails."]
    return subject, "\n".join(lines)
