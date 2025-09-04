import csv, re, pathlib, tempfile

def make_manifest(root="data/recordings", out_csv="data/dataset/manifest.csv"):
    root = pathlib.Path(root)
    rows = []

    # フォルダはソートして決定性を担保
    for folder in sorted(root.glob("str*_*")):  # 例: str2_HRE_REG_NEC_STRONG_PICK
        if not folder.is_dir():
            continue
        m = re.match(r"^str(?P<string>[1-6])_(?P<cond>.+)$", folder.name)
        if not m:
            continue
        string = int(m["string"])
        cond = m["cond"]

        # ファイルもソート
        for f in sorted(folder.glob("*.wav")):
            m2 = re.match(r"^.*_(?P<num>\d+)\.wav$", f.name)
            if not m2:
                continue
            fret = int(m2["num"]) - 1  # 01 -> 0

            open_midi = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40}[string]
            note_midi = open_midi + fret

            rows.append({
                "relpath": str(f.relative_to(root)),
                "string": string,
                "fret": fret,
                "note_midi": note_midi,
                "condition": cond,
                "source_file": f.name,
            })

    fieldnames = ["relpath","string","fret","note_midi","condition","source_file"]

    out_path = pathlib.Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 空でもヘッダを書きたいので rows の有無に依らず書く
    with tempfile.NamedTemporaryFile("w", delete=False, newline="", dir=str(out_path.parent)) as tf:
        writer = csv.DictWriter(tf, fieldnames=fieldnames)
        writer.writeheader()
        if rows:
            writer.writerows(rows)
        tmp_name = tf.name
    pathlib.Path(tmp_name).replace(out_path)

    print(f"[OK] {len(rows)} samples written to {out_path}")

if __name__ == "__main__":
    make_manifest()
