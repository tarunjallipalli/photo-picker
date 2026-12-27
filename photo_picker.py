#!/usr/bin/env python3
"""Photo Picker: keep the best photo from each set of duplicate or similar shots."""

import argparse
import csv
import hashlib
import shutil
import sys
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

try:
    import cv2
    import mediapipe as mp
    import numpy as np
    from PIL import Image, ImageOps
except ImportError:
    sys.exit("Missing libraries. Run: pip install -r requirements.txt")

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIF = True
except ImportError:
    HEIF = False

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
if HEIF:
    EXTENSIONS |= {".heic", ".heif"}

MODEL_PATH = Path(__file__).resolve().parent / "face_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")


@dataclass
class Face:
    x: float  # centre and width, as a fraction of the photo size
    y: float
    width: float
    sharpness: float
    smile: float
    eyes_open: float


@dataclass
class Photo:
    path: Path
    digest: str
    phash: int
    hist: np.ndarray
    taken: float  # EXIF capture time, 0 if unknown
    pixels: int
    sharpness: float
    exposure: float
    contrast: float
    face_sharpness: float
    faces: int
    smile: float  # 0-1, average over faces
    eyes_open: float  # 0-1, average over faces
    people: list  # one Face per detected person
    features: tuple  # key points and descriptors, to line two photos up
    small: np.ndarray  # small grayscale copy, to compare what changed
    closed: int = 0  # people with eyes closed here but open in a similar shot
    score: float = 0.0


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def perceptual_hash(gray):
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    low = cv2.dct(np.float32(small))[:8, :8].flatten()
    median = np.median(low[1:])
    return sum(1 << i for i, v in enumerate(low) if v > median)


def capture_time(img):
    try:
        exif = img.getexif()
        value = exif.get_ifd(0x8769).get(36867) or exif.get(306)
        return datetime.strptime(value, "%Y:%m:%d %H:%M:%S").timestamp()
    except Exception:
        return 0.0


def load_face_model():
    """Download the face model on first run, then load it."""
    if not MODEL_PATH.exists():
        print("Downloading face model (about 4 MB, first run only)...")
        partial = MODEL_PATH.with_suffix(".part")
        try:
            urllib.request.urlretrieve(MODEL_URL, partial)
            partial.replace(MODEL_PATH)
        except OSError as error:
            sys.exit(f"Could not download the face model: {error}\n"
                     f"Download it in a browser from {MODEL_URL}\n"
                     f"and save it as {MODEL_PATH}")
    options = mp.tasks.vision.FaceLandmarkerOptions(
        # Passing bytes avoids failures with non-English characters in Windows paths
        base_options=mp.tasks.BaseOptions(model_asset_buffer=MODEL_PATH.read_bytes()),
        output_face_blendshapes=True,
        num_faces=10,
    )
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


def tiles(width, height):
    """The whole photo, then overlapping sections: the model misses small faces."""
    yield 0, 0, width, height
    for n in (2, 3, 4):
        w, h = width * 2 // (n + 1), height * 2 // (n + 1)
        for i in range(n):
            for j in range(n):
                yield i * w // 2, j * h // 2, w, h


def read_faces(rgb, gray, model):
    """Return one Face for every person found."""
    height, width = gray.shape
    found = []  # each entry: all sightings of one person, as (box, blink, smile)
    for number, (left, top, w, h) in enumerate(tiles(width, height)):
        part = np.ascontiguousarray(rgb[top:top + h, left:left + w])
        result = model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=part))
        for marks, shapes in zip(result.face_landmarks, result.face_blendshapes):
            xs = [min(max(left + m.x * w, 0), width - 1) for m in marks]
            ys = [min(max(top + m.y * h, 0), height - 1) for m in marks]
            box = (min(xs), min(ys), max(xs), max(ys))
            value = {s.category_name: s.score for s in shapes}
            sighting = (box, (value["eyeBlinkLeft"] + value["eyeBlinkRight"]) / 2,
                        (value["mouthSmileLeft"] + value["mouthSmileRight"]) / 2, number)
            cx, cy, size = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0]
            for person in found:
                a = person[0][0]
                limit = 0.5 * max(size, a[2] - a[0])
                if abs(cx - (a[0] + a[2]) / 2) < limit and abs(cy - (a[1] + a[3]) / 2) < limit:
                    person.append(sighting)
                    break
            else:
                found.append([sighting])

    faces = []
    for person in found:
        # A face seen in only one section is usually a false alarm
        if len(person) < 2 and person[0][3] != 0:
            continue
        x1, y1, x2, y2 = (int(v) for v in np.median([s[0] for s in person], axis=0))
        crop = cv2.resize(gray[y1:y2 + 1, x1:x2 + 1], (256, 256), interpolation=cv2.INTER_AREA)
        blink = float(np.median([s[1] for s in person]))
        faces.append(Face(
            x=(x1 + x2) / 2 / width,
            y=(y1 + y2) / 2 / height,
            width=(x2 - x1) / width,
            sharpness=cv2.Laplacian(crop, cv2.CV_64F).var(),
            smile=float(np.median([s[2] for s in person])),
            # About 0.25 or less is open; 0.55 or more is closed
            eyes_open=min(max((0.55 - blink) / 0.3, 0.0), 1.0),
        ))
    return faces


def shrink(gray):
    scale = 512 / max(gray.shape)
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def scene_features(gray):
    points, descriptors = cv2.ORB_create(1500).detectAndCompute(shrink(gray), None)
    return np.float32([k.pt for k in points]), descriptors


def changed_area(a, b):
    """Line b up with a and return the fraction (0-1) of the picture that differs.

    Returns None if the two photos cannot be lined up.
    """
    (points_a, desc_a), (points_b, desc_b) = a.features, b.features
    if desc_a is None or desc_b is None or min(len(desc_a), len(desc_b)) < 2:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc_b, desc_a, k=2)
    good = [m[0] for m in pairs if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    if len(good) < 30:
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(
        np.float32([points_b[m.queryIdx] for m in good]),
        np.float32([points_a[m.trainIdx] for m in good]))
    if matrix is None or inliers.sum() < 30 or not 0.7 < np.hypot(*matrix[:, 0]) < 1.4:
        return None

    size = (a.small.shape[1], a.small.shape[0])
    warped = cv2.warpAffine(b.small, matrix, size)
    covered = cv2.warpAffine(np.ones_like(b.small), matrix, size)
    first = cv2.GaussianBlur(a.small, (0, 0), 2).astype(float)
    second = cv2.GaussianBlur(warped, (0, 0), 2).astype(float)
    changed = compared = 0
    block = 32
    for top in range(0, size[1] - block + 1, block):
        for left in range(0, size[0] - block + 1, block):
            area = np.s_[top:top + block, left:left + block]
            if not covered[area].all():
                continue
            u = first[area] - first[area].mean()
            v = second[area] - second[area].mean()
            if max(u.std(), v.std()) <= 8:  # plain wall or floor tells us nothing
                continue
            compared += 1
            match = (u * v).sum() / (np.sqrt((u * u).sum() * (v * v).sum()) + 1e-6)
            changed += match < 0.5
    return changed / compared if compared else None


def analyse(path, model):
    with Image.open(path) as img:
        taken = capture_time(img)
        pixels = img.width * img.height
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((2400, 2400))
        rgb = np.array(img)
    full_gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    faces = read_faces(rgb, full_gray, model)
    scale = min(1.0, 1024 / max(rgb.shape[:2]))
    rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist)

    mean = gray.mean()
    clipped = np.mean((gray < 5) | (gray > 250))
    exposure = max(0.0, 1 - abs(mean - 128) / 128) * (1 - clipped)

    return Photo(
        path=path,
        digest=file_digest(path),
        phash=perceptual_hash(gray),
        hist=hist,
        taken=taken,
        pixels=pixels,
        sharpness=cv2.Laplacian(gray, cv2.CV_64F).var(),
        exposure=exposure,
        contrast=float(gray.std()),
        face_sharpness=float(np.mean([f.sharpness for f in faces])) if faces else 0.0,
        faces=len(faces),
        smile=float(np.mean([f.smile for f in faces])) if faces else 0.0,
        eyes_open=float(np.mean([f.eyes_open for f in faces])) if faces else 0.0,
        people=faces,
        features=scene_features(gray),
        small=shrink(gray),
    )


def similar(a, b, threshold):
    """Same moment: the background AND the people and poses must match."""
    if a.digest == b.digest:
        return True
    distance = bin(a.phash ^ b.phash).count("1")
    colour = cv2.compareHist(a.hist, b.hist, cv2.HISTCMP_CORREL)
    gap = abs(a.taken - b.taken) if a.taken and b.taken else 0
    if gap > 3600:  # over an hour apart: only near-identical copies match
        return distance <= 4 and colour > 0.9
    if colour <= 0.6:
        return False
    changed = changed_area(a, b)
    if changed is None:  # could not line them up, so require a very close match
        return distance <= threshold * 0.6
    # A shared background is not enough: little of the picture may differ
    return changed <= threshold * 0.03


def group_photos(photos, threshold):
    """Compare with each group's first photo, so unrelated shots don't chain together."""
    groups = []
    for photo in sorted(photos, key=lambda p: (p.taken, str(p.path))):
        for group in groups:
            if similar(group[0], photo, threshold):
                group.append(photo)
                break
        else:
            groups.append([photo])
    return groups


def match_people(group):
    """Link the same person across similar shots by their position in the frame."""
    people = []  # each entry: {photo index: Face}
    for index, photo in enumerate(group):
        for face in photo.people:
            near = [(abs(face.x - o.x) + abs(face.y - o.y), n)
                    for n, person in enumerate(people) if index not in person
                    for o in [next(iter(person.values()))]
                    if abs(face.x - o.x) < 1.5 * max(face.width, o.width)
                    and abs(face.y - o.y) < 1.5 * max(face.width, o.width)]
            if near:
                people[min(near)[1]][index] = face
            else:
                people.append({index: face})
    return people


def pick_best(group):
    """Fewest closed eyes first, then the best score within the group."""
    def ratio(photo, name):
        top = max(getattr(p, name) for p in group)
        return getattr(photo, name) / top if top else 0.0

    # Only people seen in two or more shots can be compared fairly
    people = [person for person in match_people(group) if len(person) > 1]
    for index, p in enumerate(group):
        p.closed = sum(1 for person in people if index in person
                       and person[index].eyes_open < 0.5
                       and max(f.eyes_open for f in person.values()) - person[index].eyes_open > 0.4)
        if p.faces:
            smiles = [person[index].smile / max(max(f.smile for f in person.values()), 0.2)
                      for person in people if index in person]
            smile = np.mean(smiles) if smiles else ratio(p, "smile")
            p.score = float(0.35 * smile + 0.20 * p.eyes_open
                            + 0.20 * ratio(p, "face_sharpness") + 0.10 * ratio(p, "faces")
                            + 0.05 * ratio(p, "sharpness") + 0.05 * p.exposure
                            + 0.05 * ratio(p, "pixels"))
        else:
            p.score = float(0.50 * ratio(p, "sharpness") + 0.20 * p.exposure
                            + 0.10 * ratio(p, "contrast") + 0.20 * ratio(p, "pixels"))

    def rank(p):
        blurry = bool(p.faces) and ratio(p, "face_sharpness") < 0.3
        return (not blurry, -p.closed, p.score, p.pixels, p.path.stat().st_size)

    return max(group, key=rank)


def unique_target(folder, name):
    target = folder / name
    n = 1
    while target.exists():
        target = folder / f"{Path(name).stem}_{n}{Path(name).suffix}"
        n += 1
    return target


def write_report(output, groups, winners):
    report = unique_target(output, "photo_picker_report.csv")
    with open(report, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "status", "score", "faces", "smile", "eyes_open", "closed_eyes", "file"])
        for number, (group, best) in enumerate(zip(groups, winners), 1):
            for p in group:
                status = "SELECTED" if p is best else "skipped"
                writer.writerow([number, status, f"{p.score:.3f}", p.faces,
                                 f"{p.smile:.2f}", f"{p.eyes_open:.2f}", p.closed, str(p.path)])
    return report


def clean_path(text):
    return Path(text.strip().strip("\"'")).expanduser().resolve()


def main():
    parser = argparse.ArgumentParser(description="Copy the best photo of each similar set.")
    parser.add_argument("-i", "--input", help="folder containing your photos")
    parser.add_argument("-o", "--output", help="folder to copy the best photos into")
    parser.add_argument("-t", "--threshold", type=int, default=10,
                        help="similarity, 0-32. Higher groups more photos (default: 10)")
    parser.add_argument("-y", "--yes", action="store_true", help="copy without asking")
    parser.add_argument("--dry-run", action="store_true", help="show counts only")
    args = parser.parse_args()

    source = clean_path(args.input or input("Input folder path: "))
    if not source.is_dir():
        sys.exit(f"Input folder not found: {source}")
    output = clean_path(args.output or input("Output folder path: "))
    if output == source or source in output.parents:
        sys.exit("Output folder must be outside the input folder.")
    if output.exists() and not output.is_dir():
        sys.exit("Output path is a file, not a folder.")

    files = sorted(p for p in source.rglob("*")
                   if p.is_file() and p.suffix.lower() in EXTENSIONS
                   and not p.name.startswith("._"))
    if not files:
        sys.exit("No supported photos found in the input folder.")

    model = load_face_model()
    photos, failed = [], []
    for number, path in enumerate(files, 1):
        print(f"\rAnalysing {number}/{len(files)}", end="", flush=True)
        try:
            photos.append(analyse(path, model))
        except Exception as error:
            failed.append((path, error))
    print()

    groups = group_photos(photos, args.threshold)
    winners = [pick_best(g) for g in groups]
    exact = len(photos) - len({p.digest for p in photos})

    print("\n---------- SUMMARY ----------")
    print(f"Total photos in input folder : {len(files)}")
    print(f"Photos to be copied          : {len(winners)}")
    print(f"Exact duplicates             : {exact}")
    print(f"Other similar shots skipped  : {len(photos) - len(winners) - exact}")
    print(f"Unreadable files             : {len(failed)}")
    print("-----------------------------")
    for path, error in failed:
        print(f"  Could not read {path}: {error}")
    if not HEIF:
        print("Note: HEIC files are ignored. Install pillow-heif to include them.")

    if args.dry_run or not winners:
        return
    if not args.yes and input(f"\nCopy {len(winners)} photos to {output}? [y/N]: ").strip().lower() != "y":
        print("Cancelled. Nothing was copied.")
        return

    output.mkdir(parents=True, exist_ok=True)
    for best in winners:
        shutil.copy2(best.path, unique_target(output, best.path.name))
    report = write_report(output, groups, winners)
    print(f"Done. Copied {len(winners)} photos.\nReport: {report}")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit("\nCancelled.")
