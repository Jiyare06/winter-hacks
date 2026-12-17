"""Live CAMS-vs-station check from the watcher's hourly log (ReadingsTable, rows with pk "hist#<cell>").

Our CAMS x1.25 correction was fitted on daily 2023-24 data from three cities. This report re-checks it on this
winter's hourly pairs, only where a fresh station within 25 km reported (station_usable) so the comparison is fair:

    python infra/validation_report.py --stack hazebusters [--region ap-south-1]

Prints the median station/CAMS PM2.5 ratio per cell and overall, plus how often both put the hour in the same
CPCB band. Needs AWS credentials with dynamodb:Scan on the table (read-only).
"""

import argparse
import statistics
from collections import defaultdict

import boto3


def table_name(stack: str, region: str) -> str:
    outputs = boto3.client("cloudformation", region_name=region).describe_stacks(StackName=stack)["Stacks"][0]["Outputs"]
    return next(o["OutputValue"] for o in outputs if o["OutputKey"] == "ReadingsTableName")


def rows(name: str, region: str):
    table, kwargs = boto3.resource("dynamodb", region_name=region).Table(name), {}
    while True:
        page = table.scan(**kwargs)
        for it in page.get("Items", []):
            if it["pk"].startswith("hist#"):
                yield it
        if "LastEvaluatedKey" not in page:
            return
        kwargs["ExclusiveStartKey"] = page["LastEvaluatedKey"]


def band(aqi) -> int:
    return 0 if aqi <= 100 else 1 if aqi <= 300 else 2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stack", default="hazebusters")
    ap.add_argument("--region", default="ap-south-1")
    a = ap.parse_args()

    per_cell, agree, total = defaultdict(list), 0, 0
    for r in rows(table_name(a.stack, a.region), a.region):
        # Fair pairs only: a usable station, and an unscaled CAMS value (scaled only when the model was used).
        if not r.get("station_usable") or r.get("cams_scaled") or not r.get("station_pm25") or not r.get("cams_pm25"):
            continue
        per_cell[r["pk"][5:]].append(float(r["station_pm25"]) / float(r["cams_pm25"]))
        if r.get("station_aqi") is not None and r.get("cams_aqi") is not None:
            total += 1
            agree += band(int(r["station_aqi"])) == band(int(r["cams_aqi"]))

    if not per_cell:
        print("No usable station/CAMS pairs yet. The watcher logs one row per watched cell per hour.")
        return
    print(f"{'cell':<16} {'hours':>5} {'median station/CAMS':>20}")
    for c, ratios in sorted(per_cell.items()):
        print(f"{c:<16} {len(ratios):>5} {statistics.median(ratios):>20.2f}")
    every = [x for v in per_cell.values() for x in v]
    print(f"\nall cells: {len(every)} hours, median ratio {statistics.median(every):.2f} (our correction: 1.25)")
    if total:
        print(f"same 3-band (Good-Satisfactory / Moderate-Poor / Very Poor-Severe): {agree}/{total} = {agree / total:.0%}")


if __name__ == "__main__":
    main()
