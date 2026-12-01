"""Fetch redistributable assets from their original public repositories.

Run once when refreshing bundled assets; the application itself stays offline.
No private files or credentials are uploaded. Existing assets are left intact.
"""

from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1] / "assets"
HEADERS = {"User-Agent": "AgriVision-AI-demo-asset-fetcher"}


def fetch(url):
    with urlopen(Request(url, headers=HEADERS), timeout=40) as response:
        return response.read()


def save(path, url):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(fetch(url))
    return {"file": path.relative_to(ROOT).as_posix(), "url": url,
            "sha256": sha256(path.read_bytes()).hexdigest()}


def main():
    sources = []
    for family, filename in (("fraunces", "Fraunces[SOFT,WONK,opsz,wght].ttf"),
                             ("fraunces", "Fraunces-Italic[SOFT,WONK,opsz,wght].ttf"),
                             ("bevietnampro", "BeVietnamPro-Regular.ttf"),
                             ("bevietnampro", "BeVietnamPro-Medium.ttf"),
                             ("bevietnampro", "BeVietnamPro-SemiBold.ttf")):
        url = "https://raw.githubusercontent.com/google/fonts/main/ofl/" + family + "/" + quote(filename)
        sources.append(save(ROOT / "fonts" / filename, url))
    for family in ("fraunces", "bevietnampro"):
        sources.append(save(ROOT / "fonts" / (family + "-OFL.txt"),
                            f"https://raw.githubusercontent.com/google/fonts/main/ofl/{family}/OFL.txt"))

    photos = {}
    categories = {"health": "Corn_(maize)___healthy", "rust": "Corn_(maize)___Common_rust_",
                  "other": "Corn_(maize)___Northern_Leaf_Blight"}
    for key, category in categories.items():
        metadata = json.loads(fetch("https://api.github.com/repos/spMohanty/PlantVillage-Dataset/contents/raw/color/" + quote(category)))
        original = next(item for item in sorted(metadata, key=lambda x: x["name"])
                        if item["name"].lower().endswith((".jpg", ".jpeg")))
        photos[key] = {**save(ROOT / "samples" / (key + ".jpg"), original["download_url"]),
                       "category": category, "original_name": original["name"],
                       "git_blob_sha": original["sha"], "license": "CC BY-SA 3.0",
                       "attribution": "PlantVillage — Mohanty, Hughes & Salathé",
                       "license_source": "https://huggingface.co/datasets/mohanty/PlantVillage",
                       "modified": False}
    manifest = {"fonts": sources, "photos": photos,
                "notice": "External illustration photographs, not the project's training dataset. MS/HS demo arrays are synthetic and are not paired sensor measurements."}
    (ROOT / "sources.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"fonts": len(sources), "photos": len(photos), "manifest": str(ROOT / "sources.json")}, indent=2))


if __name__ == "__main__":
    main()
