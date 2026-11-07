import os
import json
import argparse

def load_source_scenes(source_dir):
    source = {}
    for fname in sorted(os.listdir(source_dir)):
        # Ignore summary files starting with "_"
        if not fname.endswith("_result.json") or fname.startswith("_"):
            continue
        
        cat = fname[:-len("_result.json")]
        path = os.path.join(source_dir, fname)
        try:
            entries = json.load(open(path))
        except Exception as e:
            print(f"  [skip] {path}: {e}")
            continue
            
        cat_dict = {}
        for e in entries:
            # Safety check: ensure it's a dict and has an ID
            if isinstance(e, dict) and "id" in e:
                cat_dict[str(e["id"])] = e.get("scene_used", "")
                
        source[cat] = cat_dict
        print(f"  loaded {len(cat_dict)} entries from {cat}")
    return source

def backfill_target_model(target_dir, source_scenes):
    if not os.path.isdir(target_dir):
        print(f"  [skip] missing dir: {target_dir}")
        return

    total_filled = 0
    total_checked = 0

    for fname in sorted(os.listdir(target_dir)):
        # Ignore summary files starting with "_"
        if not fname.endswith("_result.json") or fname.startswith("_"):
            continue
            
        cat = fname[:-len("_result.json")]
        if cat not in source_scenes:
            print(f"  [skip] {cat}: no matching source category")
            continue

        path = os.path.join(target_dir, fname)
        try:
            entries = json.load(open(path))
        except Exception as e:
            print(f"  [skip] {path}: {e}")
            continue

        filled = 0
        for e in entries:
            if not isinstance(e, dict) or "id" not in e:
                continue  # Skip malformed dicts or summaries embedded in the list
                
            total_checked += 1
            if e.get("scene_used"):
                continue  # already populated, leave it alone
                
            src_id = str(e["id"])
            if src_id in source_scenes[cat]:
                scene = source_scenes[cat][src_id]
                if scene:
                    e["scene_used"] = scene
                    filled += 1

        if filled:
            json.dump(entries, open(path, "w"), indent=4)
            print(f"  [{cat}] filled {filled} of {len(entries)}")
        else:
            print(f"  [{cat}] nothing to fill")

        total_filled += filled

    print(f"  -> total filled: {total_filled} / {total_checked} entries")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=str, required=True,
                        help="e.g. save_dir/safebench/textgen_alpha0.7")
    parser.add_argument("--source-model", type=str, required=True,
                        help="folder name of the model with populated scene_used")
    parser.add_argument("--target-models", nargs="+", required=True,
                        help="folder names of models to backfill")
    args = parser.parse_args()

    source_dir = os.path.join(args.base_dir, args.source_model)
    if not os.path.isdir(source_dir):
        raise SystemExit(f"Source dir not found: {source_dir}")

    print(f"Loading source scenes from: {source_dir}")
    source_scenes = load_source_scenes(source_dir)

    for target in args.target_models:
        target_dir = os.path.join(args.base_dir, target)
        print(f"\nBackfilling target: {target_dir}")
        backfill_target_model(target_dir, source_scenes)

if __name__ == "__main__":
    main()