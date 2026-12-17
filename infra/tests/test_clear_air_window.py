"""Clear Air Window Lambdas (compare, watches, watcher) with DynamoDB/SNS faked and air_for stubbed."""

import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import hb_common
from air import combine

FUNCS = Path(__file__).resolve().parents[1] / "functions"
IST = timezone(timedelta(hours=5, minutes=30))
NOW = datetime(2026, 12, 18, 9, 0, tzinfo=IST)


def load(name):
    spec = importlib.util.spec_from_file_location(f"fn_{name}", FUNCS / name / "app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeTable:
    def __init__(self, key="watch_id"):
        self.items, self.key = {}, key

    def _k(self, key):
        return tuple(sorted(key.items()))

    def put_item(self, Item):
        k = {"pk": Item["pk"], "sk": Item["sk"]} if self.key == "pk" else {self.key: Item[self.key]}
        self.items[self._k(k)] = dict(Item)

    def get_item(self, Key):
        it = self.items.get(self._k(Key))
        return {"Item": dict(it)} if it else {}

    def delete_item(self, Key):
        self.items.pop(self._k(Key), None)

    def update_item(self, Key, UpdateExpression, ExpressionAttributeNames, ExpressionAttributeValues):
        it = self.items[self._k(Key)]
        for alias, field in ExpressionAttributeNames.items():
            it[field] = ExpressionAttributeValues[":" + alias[1:]]

    def scan(self, **kw):
        return {"Items": [dict(v) for v in self.items.values()]}


class FakeSNS:
    class exceptions:
        class NotFoundException(Exception):
            pass

    def __init__(self):
        self.subs, self.published, self.unsubscribed = [], [], []

    def subscribe(self, **kw):
        self.subs.append(kw)
        return {"SubscriptionArn": "arn:aws:sns:ap-south-1:1:t:abc"}

    def unsubscribe(self, SubscriptionArn):
        self.unsubscribed.append(SubscriptionArn)

    def publish(self, **kw):
        self.published.append(kw)


def fake_air_for(aqi_by_lat):
    def air_for(lat, lon, token, now=None, profile="general"):
        aqi = aqi_by_lat[round(lat, 1)]
        outdoor = combine.decide(aqi)[0]
        win = {"start": "2026-12-18T12:00:00+05:30", "end": "2026-12-18T15:00:00+05:30"} if outdoor == "yes" else None
        return {"air": {"measured": {"station": "S", "dist_km": 3.0, "updated_at": NOW.isoformat(), "aqi_cpcb": aqi,
                                     "pm25": 40.0, "band": 1},
                        "modelled": {"pm25": 33.0, "aqi_cpcb": aqi - 10}, "aqi_cpcb": aqi, "band": 1,
                        "used": "measured", "confidence": "high", "confidence_reason": "x"},
                "decision": {"for": "today", "outdoor": outdoor, "best_window": win, "reason_code": "x"},
                "forecast_today": [], "forecast_tomorrow": [], "caveats": [],
                "station": {"name": "S", "dist_km": 3.0, "updated_at": NOW.isoformat(), "age_min": 10,
                            "usable": True, "kind": "reporting"}}
    return air_for


GROUNDS = [{"name": "North nets", "lat": 23.4, "lon": 85.3}, {"name": "South ground", "lat": 23.2, "lon": 85.3}]


def event(method, body=None, watch_id=None):
    return {"requestContext": {"http": {"method": method}}, "body": json.dumps(body) if body is not None else None,
            "pathParameters": {"id": watch_id} if watch_id else None}


# --- cache ---------------------------------------------------------------------------------------------------


def test_cache_hit_within_window_and_miss_after():
    t, calls = FakeTable("pk"), []
    fetch = lambda: calls.append(1) or {"air": {"x": 1}}
    out, hit = hb_common.cached_air(t, 23.4, 85.3, "practice", fetch, now=NOW)
    assert not hit and len(calls) == 1
    out, hit = hb_common.cached_air(t, 23.4, 85.3, "practice", fetch, now=NOW + timedelta(minutes=5))
    assert hit and out == {"air": {"x": 1}} and len(calls) == 1
    _, hit = hb_common.cached_air(t, 23.4, 85.3, "practice", fetch, now=NOW + timedelta(minutes=25))
    assert not hit and len(calls) == 2


def test_cache_failure_never_breaks_a_check():
    class Broken:
        def get_item(self, **k): raise RuntimeError("ddb down")
        def put_item(self, **k): raise RuntimeError("ddb down")
    out, hit = hb_common.cached_air(Broken(), 1, 2, "general", lambda: {"ok": True}, now=NOW)
    assert out == {"ok": True} and not hit


def test_emf_record_shape(capsys):
    hb_common.emf({"AlertsSent": 2}, {"Function": "watcher"})
    rec = json.loads(capsys.readouterr().out)
    assert rec["AlertsSent"] == 2 and rec["Function"] == "watcher"
    assert rec["_aws"]["CloudWatchMetrics"][0]["Namespace"] == "HazeBusters"


# --- compare ---------------------------------------------------------------------------------------------------


def test_compare_endpoint(monkeypatch):
    mod = load("compare")
    monkeypatch.setattr(combine, "air_for", fake_air_for({23.4: 80, 23.2: 250}))
    monkeypatch.setattr(mod, "readings", FakeTable("pk"))
    r = mod.handler(event("POST", {"profile": "practice", "grounds": GROUNDS}), None)
    body = json.loads(r["body"])
    assert r["statusCode"] == 200 and body["verdict"]["best"] == "North nets"
    assert body["grounds"][0]["source_line"].startswith("Station S")


def test_compare_rejects_bad_input():
    mod = load("compare")
    assert mod.handler(event("POST", {"grounds": []}), None)["statusCode"] == 400
    assert mod.handler(event("POST", {"grounds": GROUNDS, "profile": "pilot"}), None)["statusCode"] == 400
    assert mod.handler({"body": "not json"}, None)["statusCode"] == 400


# --- watches ---------------------------------------------------------------------------------------------------


def test_watch_lifecycle(monkeypatch):
    mod = load("watches")
    t, sns = FakeTable(), FakeSNS()
    monkeypatch.setattr(mod, "table", t)
    monkeypatch.setattr(mod, "sns", sns)
    r = mod.handler(event("POST", {"name": "Campus nets", "grounds": GROUNDS, "email": "captain@college.ac.in"}), None)
    assert r["statusCode"] == 201
    wid = json.loads(r["body"])["watch_id"]
    assert json.loads(sns.subs[0]["Attributes"]["FilterPolicy"]) == {"watch_id": [wid]}
    got = json.loads(mod.handler(event("GET", watch_id=wid), None)["body"])
    assert got["email"] == "c******@college.ac.in" and len(got["grounds"]) == 2
    assert "captain" not in json.dumps(got)
    assert mod.handler(event("DELETE", watch_id=wid), None)["statusCode"] == 200
    assert sns.unsubscribed == ["arn:aws:sns:ap-south-1:1:t:abc"]
    assert mod.handler(event("GET", watch_id=wid), None)["statusCode"] == 404


@pytest.mark.parametrize("body", [
    {"grounds": GROUNDS, "email": "nope"},
    {"grounds": [], "email": "a@b.co"},
    {"grounds": GROUNDS, "email": "a@b.co", "profile": "pilot"},
])
def test_watch_validation(monkeypatch, body):
    mod = load("watches")
    monkeypatch.setattr(mod, "sns", FakeSNS())
    monkeypatch.setattr(mod, "table", FakeTable())
    assert mod.handler(event("POST", body), None)["statusCode"] == 400


# --- watcher ---------------------------------------------------------------------------------------------------


def test_watcher_alerts_once_and_logs_history(monkeypatch):
    mod = load("watcher")
    watches, readings, sns = FakeTable(), FakeTable("pk"), FakeSNS()
    watches.put_item(Item={"watch_id": "w1", "name": "Campus nets", "profile": "practice",
                           "grounds_json": json.dumps(GROUNDS)})
    monkeypatch.setattr(mod, "watches", watches)
    monkeypatch.setattr(mod, "readings", readings)
    monkeypatch.setattr(mod, "sns", sns)
    monkeypatch.setattr(combine, "air_for", fake_air_for({23.4: 80, 23.2: 250}))

    totals = mod.handler({}, None)
    assert totals["AlertsSent"] == 1 and totals["WatchesChecked"] == 1
    msg = sns.published[0]
    assert msg["MessageAttributes"]["watch_id"]["StringValue"] == "w1"
    assert msg["Subject"].startswith("Clear-air window")
    hist = [v for v in readings.items.values() if v["pk"].startswith("hist#")]
    assert len(hist) == 2 and all(h["station_aqi"] and h["cams_aqi"] for h in hist)

    totals = mod.handler({}, None)  # nothing changed -> no second email
    assert totals["AlertsSent"] == 0 and totals["CacheHits"] == 2


def test_watcher_survives_a_broken_watch(monkeypatch):
    mod = load("watcher")
    watches = FakeTable()
    watches.put_item(Item={"watch_id": "bad", "name": "x", "profile": "practice", "grounds_json": "not json"})
    monkeypatch.setattr(mod, "watches", watches)
    monkeypatch.setattr(mod, "readings", FakeTable("pk"))
    monkeypatch.setattr(mod, "sns", FakeSNS())
    assert mod.handler({}, None)["WatchErrors"] == 1
