"""Helpers shared by the zip Lambdas (packaged in the AirLayer next to `air` and `cpcb_aqi`).

- JSON responses for the HTTP API.
- A DynamoDB read-through cache for air snapshots (ReadingsTable, TTL), so a page refresh or the hourly watcher
  doesn't hit WAQI/Open-Meteo again for the same ~1 km cell within CACHE_MINUTES.
- An hourly history row per cell (station vs CAMS pair): the live validation log for this winter.
- CloudWatch Embedded Metric Format (EMF) lines: custom metrics from plain stdout, no extra API calls.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal

CACHE_MINUTES = 20
HISTORY_DAYS = 30
NAMESPACE = "HazeBusters"


def resp(status: int, body: dict) -> dict:
    return {"statusCode": status, "headers": {"Content-Type": "application/json"},
            "body": json.dumps(body, ensure_ascii=False, default=_json_default)}


def _json_default(o):
    if isinstance(o, Decimal):
        return int(o) if o == int(o) else float(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def cell(lat: float, lon: float) -> str:
    """~1 km cell key (2 decimals)."""
    return f"{lat:.2f},{lon:.2f}"


def cached_air(table, lat: float, lon: float, profile: str, fetch, now: datetime | None = None) -> tuple[dict, bool]:
    """-> (air_for output, from_cache). `fetch()` is called on a miss; failures to read/write the cache are ignored
    (the cache must never be the reason a check fails)."""
    now = now or datetime.now(timezone.utc)
    key = {"pk": f"cache#{cell(lat, lon)}#{profile}", "sk": "latest"}
    if table is not None:
        try:
            item = table.get_item(Key=key).get("Item")
            if item and now - datetime.fromisoformat(item["fetched_at"]) < timedelta(minutes=CACHE_MINUTES):
                return json.loads(item["air_json"]), True
        except Exception as e:  # noqa: BLE001
            print(json.dumps({"cache": "read_failed", "reason": f"{type(e).__name__}: {e}"}))
    out = fetch()
    if table is not None:
        try:
            table.put_item(Item={**key, "fetched_at": now.isoformat(),
                                 "air_json": json.dumps(out, ensure_ascii=False, default=str),
                                 "expires_at": int(time.time()) + 3600})
        except Exception as e:  # noqa: BLE001
            print(json.dumps({"cache": "write_failed", "reason": f"{type(e).__name__}: {e}"}))
    return out, False


def compare_cached(table, grounds, profile: str, token: str | None, now: datetime | None = None) -> tuple[dict, int]:
    """Clear Air Window comparison with every ground's air going through the cache. -> (comparison, cache hits)."""
    from air import combine
    from air.grounds import compare_grounds

    now = now or datetime.now().astimezone()
    hits = []

    def air_fn(lat, lon):
        out, hit = cached_air(table, lat, lon, profile,
                              lambda: combine.air_for(lat, lon, token, now=now, profile=profile), now=now)
        hits.append(hit)
        return out

    return compare_grounds(grounds, profile, token, now=now, air_fn=air_fn), sum(hits)


def history_item(lat: float, lon: float, out: dict, now: datetime) -> dict:
    """One validation-log row: the station reading (if any) next to the raw-ish CAMS value for the same hour."""
    air, st = out["air"], out.get("station") or {}
    m, mo = air.get("measured") or {}, air.get("modelled") or {}

    def num(x):
        return None if x is None else Decimal(str(x))

    item = {
        "pk": f"hist#{cell(lat, lon)}", "sk": now.replace(minute=0, second=0, microsecond=0).isoformat(),
        "used": air["used"], "aqi": int(air["aqi_cpcb"]), "confidence": air["confidence"],
        "station_aqi": m.get("aqi_cpcb"), "station_pm25": num(m.get("pm25")), "station_km": num(m.get("dist_km")),
        "station_age_min": st.get("age_min"), "station_usable": bool(st.get("usable")),
        "cams_aqi": mo.get("aqi_cpcb"), "cams_pm25": num(mo.get("pm25")),
        "cams_scaled": air["used"] == "modelled",
        "expires_at": int(time.time()) + HISTORY_DAYS * 86400,
    }
    return {k: v for k, v in item.items() if v is not None}


def emf(metrics: dict[str, float], dims: dict[str, str] | None = None, unit: str = "Count") -> None:
    """Print one CloudWatch EMF record; Lambda's log pipeline turns it into custom metrics."""
    dims = dims or {}
    print(json.dumps({
        "_aws": {"Timestamp": int(time.time() * 1000), "CloudWatchMetrics": [{
            "Namespace": NAMESPACE, "Dimensions": [list(dims)] if dims else [[]],
            "Metrics": [{"Name": k, "Unit": unit} for k in metrics]}]},
        **dims, **metrics,
    }))
