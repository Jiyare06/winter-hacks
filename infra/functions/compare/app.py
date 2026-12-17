"""POST /compare {profile, grounds: [{name, lat, lon}] (1-4)} -> Clear Air Window comparison.

Synchronous (no clip, no container): air for each ground in parallel through the DynamoDB cache, then
air.grounds.compare_grounds ranks them and says whether the best one is clearly better or too close to call.
"""

import json
import os

import boto3

from hb_common import compare_cached, emf, resp

REGION = os.environ.get("AWS_REGION", "ap-south-1")
TOKEN = os.environ.get("WAQI_TOKEN") or None
_table_name = os.environ.get("READINGS_TABLE")
readings = boto3.resource("dynamodb", region_name=REGION).Table(_table_name) if _table_name else None


def handler(event, context):
    try:
        body = json.loads(event.get("body") or "{}")
        if not isinstance(body, dict):
            raise ValueError("body must be a JSON object")
        result, cache_hits = compare_cached(readings, body.get("grounds"), body.get("profile", "practice"), TOKEN)
    except (json.JSONDecodeError, ValueError) as e:
        return resp(400, {"error": str(e)})
    emf({"GroundsCompared": len(result["grounds"]), "CacheHits": cache_hits, "GroundsFailed": len(result["failed"])},
        {"Function": "compare"})
    return resp(200, result)
