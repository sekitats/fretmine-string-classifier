import csv, re, pathlib

root = pathlib.Path("data/recordings")
rows = []

for folder in root.glob("str*_*"):  # 例: str2_HRE_REG_NEC_STRONG_PICK
    if not folder.is_dir():
        continue

    folder_name = folder.name
    # フォルダ名から string, condition を抽出
    m = re.match(r"str(?P<string>[1-6])_(?P<cond>.+)", folder_name)
    if not m:
        continue
    string = int(m["string"])
    cond = m["cond"]

    files = sorted(folder.glob("*.wav"))
    for f in files:
        # ファイル名は連番のみと仮定（例: str2_HRE_REG_NEC_STRONG_PICK_01.wav）
        m2 = re.match(r".*_(?P<num>\d+)\.wav", f.name)
        if not m2:
            continue
        fret = int(m2["num"]) - 1  # 01→fret=0

        # EADGBE 開放弦の MIDI 番号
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

# CSV 出力
out_path = pathlib.Path("data/dataset/manifest.csv")
with open(out_path, "w", newline="") as fp:
    writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"[OK] {len(rows)} samples written to {out_path}")
