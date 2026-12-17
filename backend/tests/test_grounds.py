"""Clear Air Window: ground comparison, uncertainty ranges, alert rules. No network (air_fn is faked)."""

from datetime import datetime, timedelta, timezone

import pytest

from air import combine, grounds

IST = timezone(timedelta(hours=5, minutes=30))
NOW = datetime(2026, 12, 18, 9, 0, tzinfo=IST)


def fake_air(aqi, used="measured", usable=True, outdoor=None, window=("12:00", "15:00"), pm25=None, day="today"):
    """Minimal air_for-shaped output."""
    outdoor = outdoor or combine.decide(aqi)[0]
    win = None
    if window and outdoor == "yes":
        win = {"start": f"2026-12-18T{window[0]}:00+05:30", "end": f"2026-12-18T{window[1]}:00+05:30"}
    measured = {"station": "Mandir Marg", "dist_km": 2.4, "updated_at": (NOW - timedelta(minutes=20)).isoformat(),
                "aqi_cpcb": aqi, "band": 1} if used == "measured" else None
    station = ({"name": "Mandir Marg", "dist_km": 2.4, "updated_at": measured["updated_at"], "age_min": 20,
                "usable": usable, "kind": "reporting"} if measured else
               {"name": "JH01, Jamshedpur", "dist_km": 110.0, "updated_at": None, "age_min": None,
                "usable": False, "kind": "silent"})
    return {
        "air": {"measured": measured, "modelled": {"pm25": pm25 if pm25 is not None else aqi / 2},
                "aqi_cpcb": aqi, "band": 1, "used": used, "confidence": "high", "confidence_reason": "x"},
        "decision": {"for": day, "outdoor": outdoor, "best_window": win, "reason_code": "x"},
        "forecast_today": [], "forecast_tomorrow": [], "caveats": ["first caveat"], "station": station,
    }


def run(table, profile="practice"):
    """table: {name: (lat, lon, air_output)}"""
    gs = [{"name": n, "lat": v[0], "lon": v[1]} for n, v in table.items()]
    by_pos = {(v[0], v[1]): v[2] for v in table.values()}
    return grounds.compare_grounds(gs, profile, None, now=NOW, air_fn=lambda lat, lon: by_pos[(lat, lon)])


def test_validate_grounds_rules():
    with pytest.raises(ValueError):
        grounds.validate_grounds([])
    with pytest.raises(ValueError):
        grounds.validate_grounds([{"name": "a", "lat": 1, "lon": 1}] * 5)
    with pytest.raises(ValueError):
        grounds.validate_grounds([{"name": "A", "lat": 1, "lon": 1}, {"name": "a", "lat": 2, "lon": 2}])
    with pytest.raises(ValueError):
        grounds.validate_grounds([{"name": "x", "lat": 95, "lon": 1}])
    assert grounds.validate_grounds([{"lat": "23.3", "lon": 85.3}])[0]["name"] == "Ground 1"


def test_practice_profile_exists():
    assert combine.PROFILE_WINDOWS["practice"] == (6, 18)


def test_unknown_profile():
    with pytest.raises(ValueError):
        grounds.compare_grounds([{"name": "a", "lat": 1, "lon": 1}], "pilot", None, air_fn=lambda *a: None)


def test_ranges_depend_on_data_quality():
    r = run({"Near": (28.6, 77.2, fake_air(100)), "Model": (28.9, 77.6, fake_air(100, used="modelled"))})
    rows = {x["name"]: x for x in r["grounds"]}
    assert (rows["Near"]["aqi_low"], rows["Near"]["aqi_high"]) == (85, 115)
    assert (rows["Model"]["aqi_low"], rows["Model"]["aqi_high"]) == (65, 135)
    assert rows["Model"]["data"] == "model" and rows["Near"]["data"] == "station"
    assert "isn't reporting" in rows["Model"]["source_line"]
    assert "reported 20 min ago" in rows["Near"]["source_line"]


def test_clear_winner_when_outdoor_call_differs():
    r = run({"A": (28.6, 77.2, fake_air(80)), "B": (28.9, 77.6, fake_air(240))})
    assert r["verdict"]["kind"] == "clear" and r["verdict"]["best"] == "A"
    assert "12:00-15:00" in r["verdict"]["text"]
    assert [g["name"] for g in r["grounds"]] == ["A", "B"]


def test_close_call_when_ranges_overlap():
    r = run({"A": (28.6, 77.2, fake_air(150)), "B": (28.9, 77.6, fake_air(160, used="modelled"))})
    v = r["verdict"]
    assert v["kind"] == "close" and v["best"] == "A"
    assert "model estimate" in v["text"]


def test_same_cams_cell_is_flagged():
    r = run({"A": (23.34, 85.30, fake_air(150, used="modelled", pm25=70)),
             "B": (23.36, 85.33, fake_air(150, used="modelled", pm25=70))})
    assert r["verdict"]["kind"] == "same_cell" and r["verdict"]["best"] is None


def test_failing_ground_is_reported_not_fatal():
    def air_fn(lat, lon):
        if lat > 28.7:
            raise TimeoutError("open-meteo")
        return fake_air(80)
    r = grounds.compare_grounds([{"name": "A", "lat": 28.6, "lon": 77.2}, {"name": "B", "lat": 28.9, "lon": 77.6}],
                                "practice", None, now=NOW, air_fn=air_fn)
    assert [g["name"] for g in r["grounds"]] == ["A"]
    assert r["failed"][0]["name"] == "B" and "TimeoutError" in r["failed"][0]["error"]


def test_station_info_from_combine():
    m = {"station": "X", "dist_km": 3.0, "updated_at": (NOW - timedelta(hours=5)).isoformat()}
    s = combine.station_info(m, None, NOW)
    assert s["age_min"] == 300 and s["usable"] is False and s["kind"] == "reporting"
    s = combine.station_info(None, {"code": "JH01", "city": "Jamshedpur", "dist_km": 110.0}, NOW)
    assert s["name"] == "JH01, Jamshedpur" and s["age_min"] is None and s["kind"] == "silent"
    assert combine.station_info(None, None, NOW) is None


# --- alerts ----------------------------------------------------------------------------------------------


def test_alert_on_new_window_then_quiet():
    r = run({"A": (28.6, 77.2, fake_air(80)), "B": (28.9, 77.6, fake_air(240))})
    send, why = grounds.alert_decision(r, None, None, NOW)
    assert send and why == "window_opened"
    sig = grounds.signature(r)
    assert grounds.alert_decision(r, sig, NOW.isoformat(), NOW + timedelta(hours=1)) == (False, "unchanged")


def test_window_lost_sends_immediately():
    before = run({"A": (28.6, 77.2, fake_air(80)), "B": (28.9, 77.6, fake_air(240))})
    after = run({"A": (28.6, 77.2, fake_air(230)), "B": (28.9, 77.6, fake_air(240))})
    send, why = grounds.alert_decision(after, grounds.signature(before), NOW.isoformat(), NOW + timedelta(minutes=30))
    assert send and why == "window_lost"


def test_close_call_never_alerts():
    r = run({"A": (28.6, 77.2, fake_air(150)), "B": (28.9, 77.6, fake_air(160, used="modelled"))})
    assert grounds.alert_decision(r, None, None, NOW) == (False, "not_decisive")


def test_rate_limit_for_flickering_windows():
    a = run({"A": (28.6, 77.2, fake_air(80, window=("12:00", "15:00"))), "B": (28.9, 77.6, fake_air(240))})
    b = run({"A": (28.6, 77.2, fake_air(80, window=("15:00", "18:00"))), "B": (28.9, 77.6, fake_air(240))})
    send, why = grounds.alert_decision(b, grounds.signature(a), NOW.isoformat(), NOW + timedelta(hours=1))
    assert not send and why == "rate_limited"
    send, why = grounds.alert_decision(b, grounds.signature(a), NOW.isoformat(), NOW + timedelta(hours=3))
    assert send and why == "window_opened"


def test_alert_text_mentions_every_ground_and_source():
    r = run({"A": (28.6, 77.2, fake_air(80)), "B": (28.9, 77.6, fake_air(240, used="modelled"))})
    subject, body = grounds.alert_text("Campus nets", r, "window_opened")
    assert subject == "Clear-air window: Campus nets"
    assert "- A: AQI 80" in body and "- B: AQI 240" in body and "CAMS model" in body
