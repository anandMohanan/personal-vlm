
import argparse
import base64
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
import io
from pillow_heif import register_heif_opener
register_heif_opener()
import ollama
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS
from tqdm import tqdm



SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic", ".webp", ".bmp"}

DESCRIPTIVE_PROMPT = """Look at this photo carefully. Write a single descriptive caption (2-3 sentences) covering:
- What is in the scene (people, objects, food, places, activities)
- The setting or environment
- Any notable visual details

Be specific and factual. Do not guess names. Output only the caption, nothing else."""

NARRATIVE_PROMPT = """You are looking at a personal photo from someone's life in Chennai, India. Write a short personal narrative caption (2-3 sentences) in first-person style, as if the photo owner is describing this memory.

Example style: "Had the most amazing dosa at this little place near the beach. The coconut chutney was incredible — I always come back here on Sunday mornings."

Be warm and personal. If it's food, describe it vividly. If it's a place, describe the experience. If it's people, describe the feeling of the moment (not names).
Output only the caption, nothing else."""



def extract_exif(image_path: Path) -> dict:
    """Pull date and GPS from EXIF if available."""
    meta = {}
    try:
        with Image.open(image_path) as img:
            exif_data = img._getexif()
            if not exif_data:
                return meta

            for tag_id, value in exif_data.items():
                tag = TAGS.get(tag_id, tag_id)

                if tag == "DateTimeOriginal" and isinstance(value, str):
                    try:
                        dt = datetime.strptime(value, "%Y:%m:%d %H:%M:%S")
                        meta["date"] = dt.strftime("%B %Y")
                        meta["year"] = dt.year
                    except:
                        pass

                if tag == "GPSInfo" and isinstance(value, dict):
                    try:
                        gps = {GPSTAGS.get(k, k): v for k, v in value.items()}

                        def dms_to_dd(dms, ref):
                            d, m, s = dms
                            dd = float(d) + float(m) / 60 + float(s) / 3600
                            return -dd if ref in ["S", "W"] else dd

                        lat = dms_to_dd(gps["GPSLatitude"], gps["GPSLatitudeRef"])
                        lon = dms_to_dd(gps["GPSLongitude"], gps["GPSLongitudeRef"])
                        meta["gps"] = {"lat": round(lat, 4), "lon": round(lon, 4)}
                    except:
                        pass
    except:
        pass
    return meta



def load_image_as_base64(image_path: Path, max_size: int = 1024) -> str | None:
    """Resize image and encode as base64 for Ollama."""
    try:
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            img.thumbnail((max_size, max_size), Image.LANCZOS)
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=85)
            return base64.b64encode(buffer.getvalue()).decode("utf-8")
    except Exception:
        return None



def check_ollama(model: str) -> bool:
    """Make sure Ollama is running using a simple socket check and basic request."""
    import socket
    import http.client

    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(2)
        s.connect(("127.0.0.1", 11434))
        s.close()
    except Exception:
        return False

    # 2. Model Check using raw http.client (avoids library bugs)
    try:
        conn = http.client.HTTPConnection("127.0.0.1", 11434)
        conn.request("GET", "/api/tags")
        resp = conn.getresponse()
        data = json.loads(resp.read().decode())
        available = [m["name"] for m in data.get("models", [])]
        
        if not any(model in m for m in available):
            return False
        return True
    except Exception as e:
        return False

def caption(image_b64: str, prompt: str, model: str, retries: int = 2) -> str | None:
    """Send image + prompt to Ollama, return caption text."""
    client = ollama.Client(host="http://127.0.0.1:11434")

    for attempt in range(retries + 1):
        try:
            response = client.chat(
                model=model,
                messages=[{
                    "role": "user",
                    "content": prompt,
                    "images": [image_b64]
                }]
            )
            return response["message"]["content"].strip()
        except Exception:
            if attempt < retries:
                time.sleep(2)
    return None



def already_processed_filenames(output_path: str) -> set:
    done = set()
    if os.path.exists(output_path):
        with open(output_path, "r") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    if "filename" in obj:
                        done.add(obj["filename"])
                except:
                    pass
    return done



def main():
    parser = argparse.ArgumentParser(
        description="Build a JSONL dataset from a photo folder."
    )
    parser.add_argument(
        "--photos", required=True, help="Path to folder containing your photos"
    )
    parser.add_argument(
        "--output", default="dataset.jsonl", help="Output file"
    )
    parser.add_argument(
        "--sample", type=int, default=None, help="Randomly sample N photos"
    )
    parser.add_argument(
        "--model", default="llava:13b", help="Ollama model (default: llava:13b)"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Resume interrupted run"
    )
    args = parser.parse_args()

    photos_dir = Path(args.photos).expanduser().resolve()

    if not photos_dir.exists():
        sys.exit(f"Folder not found: {photos_dir}")

    all_files = [
        f for f in photos_dir.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if not all_files:
        sys.exit(f"No supported photos found in {photos_dir}")

    print(f"\nFound {len(all_files):,} photos")

    if args.sample and args.sample < len(all_files):
        all_files = random.sample(all_files, args.sample)
        print(f" Sampled {args.sample} photos")

    if args.resume:
        done = already_processed_filenames(args.output)
        before = len(all_files)
        all_files = [f for f in all_files if f.name not in done]
        print(f"Skipping {before - len(all_files)} finished photos")

    print(f"\nChecking Ollama ({args.model})...")
    if not check_ollama(args.model):
        sys.exit(1)
    print("    Ollama ready ✓\n")

    success, skipped = 0, 0
    write_mode = "a" if args.resume else "w"

    with open(args.output, write_mode, encoding="utf-8") as out_file:
        with tqdm(all_files, unit="photo") as pbar:
            for photo_path in pbar:
                pbar.set_description(f"{success} | ⏭ {skipped}")

                image_b64 = load_image_as_base64(photo_path)
                if image_b64 is None:
                    skipped += 1
                    continue

                meta = extract_exif(photo_path)
                descriptive = caption(image_b64, DESCRIPTIVE_PROMPT, args.model)
                narrative = caption(image_b64, NARRATIVE_PROMPT, args.model)

                if not descriptive and not narrative:
                    skipped += 1
                    continue

                record = {
                    "filename": photo_path.name,
                    "path": str(photo_path),
                    "metadata": meta,
                    "captions": {
                        "descriptive": descriptive or "",
                        "narrative": narrative or "",
                    },
                    "caption": " | ".join(filter(None, [descriptive, narrative])),
                    "processed_at": datetime.now().isoformat(),
                }

                out_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_file.flush()
                success += 1

    print(f"\nDone! {success} processed, {skipped} skipped.")


if __name__ == "__main__":
    main()
