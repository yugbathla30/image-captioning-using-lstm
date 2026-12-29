"""Make the sample photos from the prepared validation photos.

The photos are part of the COCO validation split, so no model has seen them in training. Only photos whose Flickr page
showed a CC BY or CC BY-SA licence in December 2026 are used.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from captioning.records import parse_example, read_records  # noqa: E402

BY, SA = ("CC BY 2.0", "https://creativecommons.org/licenses/by/2.0/"), ("CC BY-SA 2.0", "https://creativecommons.org/licenses/by-sa/2.0/")
PHOTOS = {  # COCO id: (short name, photographer, Flickr id, licence)
    45175: ("Skateboarder and husky", "dirvish", 2273154848, BY),
    37629: ("Slice of pizza", "Rebecca Siegel", 4065044431, BY),
    25138: ("Kitten on a laptop", "Tristan Schmurr", 6563381851, BY),
    5278: ("Train at a platform", "Aubrey", 9587036347, SA),
    16193: ("Two giraffes", "John5199", 7006258134, BY),
    12959: ("Clock tower", "Elliott Brown", 9193206893, BY),
    18783: ("Cyclist with a dog", "gordon hunter", 4651404175, SA),
    13774: ("Disc at sunset", "Helmuts Rudzītis", 6837122127, SA),
}


def main(data: Path, out: Path) -> None:
    (out / "thumbnails").mkdir(parents=True, exist_ok=True)
    references = json.loads((data / "captions" / "references.json").read_text())["val"]
    found = {}
    for path in sorted((data / "images").glob("val-*.tfrecord")):
        for record in read_records(path):
            e = parse_example(record)
            if e["coco_id"] in PHOTOS:
                found[e["coco_id"]] = e
        if len(found) == len(PHOTOS):
            break
    samples = []
    for coco_id, (name, author, flickr, (licence, deed)) in PHOTOS.items():
        e, file = found[coco_id], name.lower().replace(" ", "-") + ".jpg"
        image = cv2.imdecode(np.frombuffer(e["jpeg"], np.uint8), cv2.IMREAD_COLOR)
        image = cv2.resize(image, (e["width"], e["height"]), interpolation=cv2.INTER_CUBIC)  # back to its own shape
        cv2.imwrite(str(out / file), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        small = cv2.resize(image, None, fx=200 / e["height"], fy=200 / e["height"], interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / "thumbnails" / file), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
        samples.append({"id": str(coco_id), "name": name, "file": file, "small": f"thumbnails/{file}",
                        "width": e["width"], "height": e["height"], "author": author, "source": f"https://www.flickr.com/photo.gne?id={flickr}",
                        "licence": licence, "deed": deed, "people_wrote": [r.strip() for r in references[str(coco_id)][:5]]})
    (out / "samples.json").write_text(json.dumps(samples, indent=1, ensure_ascii=False) + "\n")
    print(len(samples), "samples in", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
