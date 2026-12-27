# Photo Picker

Pick the best photo from each set of duplicate or similar shots and copy it to another folder. Photos are processed on your computer and are not uploaded. The first run downloads Google's face model (about 4 MB). The MediaPipe library may also try to contact Google's servers for its own logging. Originals are never changed or deleted.

## Install

Needs Python 3.9 or newer.

```bash
pip install -r requirements.txt
```

## Use

```bash
python photo_picker.py
```

It asks for the input and output folders, shows the counts, and asks before copying.

```bash
python photo_picker.py -i "C:\Photos\Trip" -o "C:\Photos\Best"
python photo_picker.py -i ~/Pictures/trip -o ~/Pictures/best --dry-run
```

| Option | Meaning |
|---|---|
| `-i`, `--input` | Photo folder (subfolders included) |
| `-o`, `--output` | Destination, outside the input folder |
| `-t`, `--threshold` | Similarity, 0-32 (default 10). Raise to group more, lower to group less |
| `--dry-run` | Show counts only |
| `-y`, `--yes` | Copy without asking |

## How it works

1. **Exact duplicates:** matched by SHA-256 file hash.
2. **Similar shots:** two photos are lined up and compared. They are grouped only if most of the picture matches, so different poses in the same room stay separate.
3. **Best photo:** for faces, the shot with the fewest closed eyes wins, then smile and face sharpness; otherwise on sharpness, exposure, contrast and resolution.
4. **Unique photos:** always copied.

A `photo_picker_report.csv` in the output folder shows each group and what was selected.

## Supported formats

JPG, PNG, BMP, WEBP, TIFF, HEIC/HEIF. RAW files and videos are not processed.

## Limitations

- Eye and smile detection are estimates. It does not judge composition, and very small or side-facing faces may be missed. Check the report for important photos.
- Very different angles of one scene may count as separate photos.
- Noisy (high ISO) images can score as sharper than they look.
