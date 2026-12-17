"""Clear Air Window watches: save a set of grounds and get an email when a clear-air window opens or closes.

POST   /watches        {name, profile, grounds: [{name, lat, lon}], email} -> {watch_id, status}
GET    /watches/{id}   -> the watch (email masked) with its last check
DELETE /watches/{id}   -> unsubscribes from SNS and deletes the watch

One SNS topic for all watches; each email subscription carries a filter policy {"watch_id": [id]}, so the
watcher publishes once per alert with a `watch_id` message attribute and SNS delivers it to that person only.
SNS sends its own confirmation email; nothing is delivered until the person confirms. Watches expire after
WATCH_DAYS (DynamoDB TTL), which covers one winter fortnight at a time without anyone cleaning up.
"""

import json
import os
import re
import time
import uuid
from datetime import datetime, timezone

import boto3

from air import combine
from air.grounds import validate_grounds
from hb_common import resp

REGION = os.environ.get("AWS_REGION", "ap-south-1")
TOPIC_ARN = os.environ.get("ALERTS_TOPIC_ARN", "")
WATCH_DAYS = 21
EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,190}\.[A-Za-z]{2,}$")

sns = boto3.client("sns", region_name=REGION)
table = boto3.resource("dynamodb", region_name=REGION).Table(os.environ.get("WATCHES_TABLE", "watches"))


def mask(email: str) -> str:
    user, _, domain = email.partition("@")
    return f"{user[:1]}{'*' * max(len(user) - 1, 1)}@{domain}"


def parse_new(body: dict) -> dict:
    email = str(body.get("email") or "").strip()
    if not EMAIL_RE.match(email):
        raise ValueError("a valid email is required")
    profile = body.get("profile", "practice")
    if profile not in combine.PROFILE_WINDOWS:
        raise ValueError(f"profile must be one of {sorted(combine.PROFILE_WINDOWS)}")
    name = str(body.get("name") or "My grounds").strip()[:60] or "My grounds"
    return {"email": email, "profile": profile, "name": name, "grounds": validate_grounds(body.get("grounds"))}


def create(body: dict) -> dict:
    w = parse_new(body)
    watch_id = uuid.uuid4().hex
    sub = sns.subscribe(TopicArn=TOPIC_ARN, Protocol="email", Endpoint=w["email"], ReturnSubscriptionArn=True,
                        Attributes={"FilterPolicy": json.dumps({"watch_id": [watch_id]})})
    table.put_item(Item={
        "watch_id": watch_id, "name": w["name"], "profile": w["profile"], "grounds_json": json.dumps(w["grounds"]),
        "email_masked": mask(w["email"]), "subscription_arn": sub["SubscriptionArn"],
        "created_at": datetime.now(timezone.utc).isoformat(), "expires_at": int(time.time()) + WATCH_DAYS * 86400,
    })
    return {"watch_id": watch_id, "status": "pending_confirmation",
            "message": f"Check {mask(w['email'])} and confirm the AWS notification email to start alerts."}


def public(item: dict) -> dict:
    return {"watch_id": item["watch_id"], "name": item["name"], "profile": item["profile"],
            "grounds": json.loads(item["grounds_json"]), "email": item["email_masked"],
            "created_at": item["created_at"], "expires_at": item.get("expires_at"),
            "last_checked_at": item.get("last_checked_at"), "last_alert_at": item.get("last_alert_at"),
            "last_verdict": item.get("last_verdict")}


def delete(item: dict) -> None:
    arn = item.get("subscription_arn") or ""
    if arn.startswith("arn:"):  # still "pending confirmation" -> SNS drops it by itself after 3 days
        try:
            sns.unsubscribe(SubscriptionArn=arn)
        except sns.exceptions.NotFoundException:
            pass
        except Exception as e:  # noqa: BLE001
            print(json.dumps({"unsubscribe": "failed", "reason": f"{type(e).__name__}: {e}"}))
    table.delete_item(Key={"watch_id": item["watch_id"]})


def handler(event, context):
    method = (event.get("requestContext", {}).get("http", {}) or {}).get("method", "GET")
    watch_id = (event.get("pathParameters") or {}).get("id")
    try:
        if method == "POST":
            body = json.loads(event.get("body") or "{}")
            if not isinstance(body, dict):
                raise ValueError("body must be a JSON object")
            return resp(201, create(body))
        if not watch_id:
            return resp(400, {"error": "missing watch id"})
        item = table.get_item(Key={"watch_id": watch_id}).get("Item")
        if item is None:
            return resp(404, {"error": "watch not found"})
        if method == "DELETE":
            delete(item)
            return resp(200, {"watch_id": watch_id, "status": "deleted"})
        return resp(200, public(item))
    except (json.JSONDecodeError, ValueError) as e:
        return resp(400, {"error": str(e)})
