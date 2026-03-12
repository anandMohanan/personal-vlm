
import argparse
import json
import os
import random
import sys
from pathlib import Path



QUESTION_VARIANTS = [
    "Describe this photo from my life.",
    "What's happening in this photo?",
    "Tell me about this moment.",
    "Describe what you see in this personal photo.",
    "What can you tell me about this photo?",
    "Give me a description of this photo.",
    "What does this photo show?",
    "Describe this memory.",
]

QUESTION_VARIANTS_WITH_DATE = [
    "Describe this photo from {date}.",
    "What was happening in {date} in this photo?",
    "Tell me about this memory from {date}.",
    "What's in this photo from {date}?",
]


def build_question(meta: dict) -> str:
    """Pick a random question variant, enriched with date if available."""
    date = meta.get("date")
    if date and random.random() > 0.5:
        template = random.choice(QUESTION_VARIANTS_WITH_DATE)
        return template.format(date=date)
    return random.choice(QUESTION_VARIANTS)


def build_answer(captions: dict) -> str:
    """
    Build the target answer from both caption styles.
    Randomly vary the format so the model learns both caption styles.
    """
    descriptive = captions.get("descriptive", "").strip()
    narrative   = captions.get("narrative",   "").strip()

    narrative = narrative.strip('"').strip("'")

    r = random.random()
    if r < 0.4 and descriptive and narrative:
        return f"{descriptive}\n\n{narrative}"
    elif r < 0.7 and descriptive:
        return descriptive
    elif narrative:
        return narrative
    else:
        return descriptive or narrative


def format_for_mlx(record: dict) -> dict | None:
    """
    Convert a dataset record into MLX VLM fine-tune format.

    MLX VLM expects:
    {
        "image": "<absolute path to image>",
        "messages": [
            {"role": "user",      "content": "<question>"},
            {"role": "assistant", "content": "<answer>"}
        ]
    }
    """
    path = record.get("path", "")
    if not path or not os.path.exists(path):
        return None 

    captions = record.get("captions", {})
    if not captions.get("descriptive") and not captions.get("narrative"):
        return None  

    meta     = record.get("metadata", {})
    question = build_question(meta)
    answer   = build_answer(captions)

    return {
        "image": path,
        "messages": [
            {"role": "user",      "content": question},
            {"role": "assistant", "content": answer},
        ],
        "_filename": record.get("filename", ""),
        "_date":     meta.get("date", ""),
    }


def load_jsonl(path: str) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"  Skipping line {i} (bad JSON): {e}")
    return records


def write_jsonl(records: list[dict], path: str):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")



def main():
    parser = argparse.ArgumentParser(description="Prepare dataset for MLX VLM fine-tuning.")
    parser.add_argument("--dataset",   required=True,        help="Path to dataset.jsonl from build_dataset.py")
    parser.add_argument("--out_dir",   default=".",          help="Output directory (default: current dir)")
    parser.add_argument("--val_split", type=float, default=0.2, help="Fraction for validation set (default: 0.2)")
    parser.add_argument("--seed",      type=int,   default=42,  help="Random seed for reproducibility")
    args = parser.parse_args()

    random.seed(args.seed)

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        sys.exit(f"Dataset not found: {dataset_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n Loading {dataset_path}...")
    raw_records = load_jsonl(str(dataset_path))
    print(f"    {len(raw_records)} records loaded")

    print(f"\n Formatting records for MLX VLM...")
    formatted = []
    skipped   = []

    for rec in raw_records:
        result = format_for_mlx(rec)
        if result:
            formatted.append(result)
        else:
            skipped.append(rec.get("filename", "unknown"))

    print(f"   {len(formatted)} records formatted")
    if skipped:
        print(f"  {len(skipped)} skipped (missing image file or empty captions):")
        for s in skipped[:5]:
            print(f"         - {s}")
        if len(skipped) > 5:
            print(f"         ... and {len(skipped) - 5} more")

    if len(formatted) == 0:
        sys.exit(" No valid records after formatting. Check your dataset.jsonl and image paths.")

    random.shuffle(formatted)

    if len(formatted) < 5:
        train_records = formatted
        valid_records = formatted[:1]  # at least 1 for validation
        print(f"\n⚠️   Small dataset ({len(formatted)} records) — using all for train, 1 for valid.")
        print(f"    For best results, aim for 500+ photos.")
    else:
        split_idx     = max(1, int(len(formatted) * (1 - args.val_split)))
        train_records = formatted[:split_idx]
        valid_records = formatted[split_idx:]

    train_path = out_dir / "train.jsonl"
    valid_path = out_dir / "valid.jsonl"

    write_jsonl(train_records, str(train_path))
    write_jsonl(valid_records, str(valid_path))

    print(f"     train.jsonl → {len(train_records)} records  ({train_path})")
    print(f"     valid.jsonl → {len(valid_records)} records  ({valid_path})")

    sample = train_records[0]
    print(f"  Image    : {sample['image']}")
    print(f"  Question : {sample['messages'][0]['content']}")
    print(f"  Answer   : {sample['messages'][1]['content'][:200]}...")



if __name__ == "__main__":
    main()
