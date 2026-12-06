"""Download Sentinel-2 scenes and labels from the public SEN12-FLOOD mirror."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import time
from urllib.parse import urlencode
from urllib.request import urlopen
from urllib.error import HTTPError, URLError
from xml.etree import ElementTree

CONTAINER = "https://radiantearth.blob.core.windows.net/mlhub"
PREFIX = "sen12floods/labels/s2_"
BANDS = ("B04", "B03", "B02", "B08")
# A small, deterministic download with both classes at several sites.
DEMO_SCENES = (
    ("0001", "2018-12-18"), ("0004", "2018-12-17"), ("0005", "2018-12-17"),
    ("0006", "2018-12-17"), ("0007", "2018-12-25"), ("0009", "2018-12-25"),
    ("0010", "2018-12-25"), ("0011", "2018-12-25"),
    ("0138", "2019-04-09"), ("0157", "2019-04-21"),
    ("0300", "2019-03-15"), ("0303", "2019-03-15"), ("0307", "2019-03-15"),
    ("0316", "2019-03-15"), ("0324", "2019-03-15"), ("0334", "2019-03-15"),
)


def fetch(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=25) as response:
                return response.read()
        except (URLError, TimeoutError) as error:
            if isinstance(error, HTTPError) and error.code < 500:
                raise
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def label_keys():
    marker = ""
    while True:
        query = urlencode(dict(restype="container", comp="list", prefix=PREFIX,
                               maxresults=500, marker=marker))
        listing = ElementTree.fromstring(fetch(f"{CONTAINER}?{query}"))
        for entry in listing.findall("./Blobs/Blob/Name"):
            match = re.fullmatch(r"sen12floods/labels/s2_(\d{4})_(\d{4})_(\d{2})_(\d{2})\.geojson", entry.text)
            if not match:
                continue
            tile, year, month, day = match.groups()
            yield entry.text, tile, f"{year}-{month}-{day}"
        marker = listing.findtext("NextMarker")
        if not marker:
            return


def select_scenes(tile_count):
    if tile_count is None:
        return [(f"{PREFIX}{tile}_{date.replace('-', '_')}.geojson", tile, date)
                for tile, date in DEMO_SCENES]
    sites = defaultdict(list)
    for item in label_keys():
        sites[item[1]].append(item)
    tile_ids = sorted(sites)
    count = min(tile_count, len(tile_ids)) or len(tile_ids)
    indices = (index * len(tile_ids) // count for index in range(count))
    return [item for index in indices for item in sites[tile_ids[index]]]


def download_scene(item, data):
    key, tile, date = item
    folder = data / f"{tile}_{date}"
    label_file = folder / "label.geojson"
    if label_file.exists() and all((folder / f"{band}.tif").exists() for band in BANDS):
        return True
    label = fetch(f"{CONTAINER}/{key}")
    props = json.loads(label)["properties"]
    if props.get("FULL-DATA-COVERAGE") not in (True, "True"):
        return False
    folder.mkdir(parents=True, exist_ok=True)
    try:
        for band in BANDS:
            target = folder / f"{band}.tif"
            if not target.exists():
                payload = fetch(f"{CONTAINER}/sen12floods/imagery/{tile}/S2_{date}_{band}.tif")
                temp = target.with_suffix(".part")
                temp.write_bytes(payload)
                temp.replace(target)
    except HTTPError as error:
        if error.code != 404:
            raise
        print(f"Skipping {tile} {date}: a required band is missing.", flush=True)
        return False
    temp_label = label_file.with_suffix(".part")
    temp_label.write_bytes(label)
    temp_label.replace(label_file)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/demo"))
    parser.add_argument("--tiles", type=int, help="Number of sites across the collection, or 0 for all")
    args = parser.parse_args()
    if args.tiles is not None and args.tiles < 0:
        parser.error("--tiles must be nonnegative")
    keys = select_scenes(args.tiles)
    if not keys:
        parser.error("No Sentinel-2 labels found")
    print(f"Found {len(keys)} candidate scenes. Downloading GeoTIFFs and labels...", flush=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        counts = pool.map(lambda item: download_scene(item, args.data), keys)
        print(f"{sum(counts)} complete scenes in {args.data.resolve()}")


if __name__ == "__main__":
    main()
