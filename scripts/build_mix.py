"""Build one mixed training set from several render folders, without images that show a head.

Each source is <render_dir>:<variant>:<n>. From every source the first n images (in file order)
without a head in view are taken (scripts/head_in_view.py, run here when head_in_view.csv is
missing); n = all takes every clean image. Files are copied as <variant>_<image id> into
<out>/{images,labels,labels_person,labels_dog,meta}; <out>/manifest.csv lists for every image
its variant and source, <out>/configs/<variant>.yaml the config of each source, and
<out>/summary.json the counts.

    python3 scripts/build_mix.py <out> renders/a/crowd:crowd:8000 renders/b/crowd:dogs:4000 ...
"""
import csv
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import head_in_view  # noqa: E402

SUBDIRS = ("images", "labels", "labels_person", "labels_dog", "meta")


def count_lines(p):
    return sum(1 for line in p.read_text().splitlines() if line.strip())


def main(out, sources):
    out = Path(out)
    for sub in SUBDIRS + ("configs",):
        (out / sub).mkdir(parents=True, exist_ok=True)
    manifest, summary = [], {"sources": []}
    for spec in sources:
        src, variant, n = spec.rsplit(":", 2)
        src = Path(src)
        for sub in SUBDIRS:
            if not (src / sub).is_dir():
                sys.exit(f"{src} has no {sub}/ (render with labels_person and labels_dog)")
        if not (src / "head_in_view.csv").exists():
            head_in_view.main([src])
        flags = {r["image"]: r["head_in_view"] == "1" for r in csv.DictReader(open(src / "head_in_view.csv"))}
        clean = [p.stem for p in sorted((src / "images").glob("*.jpg")) if not flags.get(p.stem, True)]
        take = clean if n == "all" else clean[:int(n)]
        if n != "all" and len(take) < int(n):
            sys.exit(f"{src}: only {len(clean)} clean images, {n} asked")
        stats = {"variant": variant, "source": str(src), "rendered": len(flags),
                 "head_in_view": sum(flags.values()), "taken": len(take),
                 "person_boxes": 0, "dog_boxes": 0, "shoe_boxes": 0, "images_with_dog": 0}
        for img in take:
            new = f"{variant}_{img}"
            shutil.copy2(src / "images" / f"{img}.jpg", out / "images" / f"{new}.jpg")
            shutil.copy2(src / "meta" / f"{img}.json", out / "meta" / f"{new}.json")
            for sub, key in (("labels", "shoe_boxes"), ("labels_person", "person_boxes"), ("labels_dog", "dog_boxes")):
                p = src / sub / f"{img}.txt"
                shutil.copy2(p, out / sub / f"{new}.txt")
                k = count_lines(p)
                stats[key] += k
                if sub == "labels_dog" and k:
                    stats["images_with_dog"] += 1
            manifest.append({"image": new, "variant": variant, "source": str(src), "source_image": img})
        if (src / "config.yaml").exists():
            shutil.copy2(src / "config.yaml", out / "configs" / f"{variant}.yaml")
        summary["sources"].append(stats)
        print(json.dumps(stats), flush=True)
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "variant", "source", "source_image"])
        w.writeheader()
        w.writerows(manifest)
    tot = {k: sum(s[k] for s in summary["sources"])
           for k in ("taken", "person_boxes", "dog_boxes", "shoe_boxes", "images_with_dog")}
    summary["total"] = tot
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("total", json.dumps(tot))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
