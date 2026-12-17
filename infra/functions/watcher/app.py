"""Hourly Clear Air Window check (Amazon EventBridge Scheduler, 06:00-19:00 IST).

For every saved watch: compare its grounds (through the shared DynamoDB cache, so grounds watched by several
people are fetched once), decide whether the change is worth an email (air.grounds.alert_decision), publish to
the SNS alerts topic with a `watch_id` attribute (the subscription's filter policy routes it), and remember what
was sent. Every distinct ~1 km cell also gets one history row per hour in ReadingsTable: the station value next to
the CAMS value, a live validation log we can use to re-fit the CAMS x1.25 correction for this winter.
"""

import json
import os
from datetime import datetime

import boto3

from air.grounds import alert_decision, alert_text, signature
from hb_common import compare_cached, emf, history_item

REGION = os.environ.get("AWS_REGION", "ap-south-1")
TOKEN = os.environ.get("WAQI_TOKEN") or None
TOPIC_ARN = os.environ.get("ALERTS_TOPIC_ARN", "")

dynamodb = boto3.resource("dynamodb", region_name=REGION)
watches = dynamodb.Table(os.environ.get("WATCHES_TABLE", "watches"))
readings = dynamodb.Table(os.environ.get("READINGS_TABLE", "readings"))
sns = boto3.client("sns", region_name=REGION)


def all_watches(table) -> list[dict]:
    items, kwargs = [], {}
    while True:
        page = table.scan(**kwargs)
        items += page.get("Items", [])
        if "LastEvaluatedKey" not in page:
            return items
        kwargs["ExclusiveStartKey"] = page["LastEvaluatedKey"]


def check(watch: dict, now: datetime, logged: set) -> dict:
    grounds = json.loads(watch["grounds_json"])
    comparison, hits = compare_cached(readings, grounds, watch["profile"], TOKEN, now=now)
    for g in comparison["grounds"]:  # one validation row per cell per hour
        item = history_item(g["lat"], g["lon"], _as_air(g), now)
        if (item["pk"], item["sk"]) not in logged:
            logged.add((item["pk"], item["sk"]))
            readings.put_item(Item=item)

    send, reason = alert_decision(comparison, watch.get("last_signature"), watch.get("last_alert_at"), now)
    fields = {"last_checked_at": now.isoformat(), "last_signature": signature(comparison),
              "last_verdict": comparison["verdict"]["text"]}
    if send:
        subject, body = alert_text(watch["name"], comparison, reason)
        sns.publish(TopicArn=TOPIC_ARN, Subject=subject, Message=body,
                    MessageAttributes={"watch_id": {"DataType": "String", "StringValue": watch["watch_id"]}})
        fields["last_alert_at"] = now.isoformat()
        fields["last_alert_reason"] = reason
    names = {f"#{k}": k for k in fields}
    watches.update_item(Key={"watch_id": watch["watch_id"]},
                        UpdateExpression="SET " + ", ".join(f"#{k} = :{k}" for k in fields),
                        ExpressionAttributeNames=names, ExpressionAttributeValues={f":{k}": v for k, v in fields.items()})
    stale = sum(1 for g in comparison["grounds"] if g["data"] != "station")
    return {"sent": send, "reason": reason, "hits": hits, "grounds": len(comparison["grounds"]), "weak_data": stale}


def _as_air(row: dict) -> dict:
    """A comparison row back into the bits of air_for output that history_item reads."""
    return {"air": {"used": row["used"], "aqi_cpcb": row["aqi"], "confidence": row["confidence"],
                    "measured": row.get("measured"), "modelled": row.get("modelled")},
            "station": row.get("station")}


def handler(event, context):
    now = datetime.now().astimezone()
    logged, totals = set(), {"WatchesChecked": 0, "AlertsSent": 0, "GroundsChecked": 0, "CacheHits": 0,
                             "WeakDataGrounds": 0, "WatchErrors": 0}
    for w in all_watches(watches):
        try:
            r = check(w, now, logged)
        except Exception as e:  # one broken watch must not stop the others
            totals["WatchErrors"] += 1
            print(json.dumps({"watch_id": w.get("watch_id"), "error": f"{type(e).__name__}: {e}"}))
            continue
        totals["WatchesChecked"] += 1
        totals["AlertsSent"] += int(r["sent"])
        totals["GroundsChecked"] += r["grounds"]
        totals["CacheHits"] += r["hits"]
        totals["WeakDataGrounds"] += r["weak_data"]
        print(json.dumps({"watch_id": w["watch_id"], **r}))
    emf(totals, {"Function": "watcher"})
    return totals
