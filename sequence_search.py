import subprocess
import itertools
import re
import os


TARGET = "01234 | 56789"


def build_cmd(pad, rot, samp, thresh, deskew):
    args = [
        "python", "recognize_cli.py",
        "--input", "image2.jpg",
        "--output", f"results\\data\\rows_inference_search_pad{pad}_rot{rot}_s{samp}_t{thresh}.csv",
        "--model", "results\\models\\augmented_model.h5",
        "--segment", "--segment-mode", "lines",
        "--row-thresh", str(thresh), "--row-smooth", "7", "--row-min-height", "5",
        "--proj-thresh", str(thresh), "--proj-smooth", "7", "--proj-min-width", "3",
        "--pad", str(pad),
        "--binarize", "--invert", "auto",
        "--filter", "none",
        "--topk", "3",
        "--tta", "--tta-rotate", str(rot), "--tta-shift", "1", "--tta-samples", str(samp),
        "--save-text", "results\\data\\recognized_sequences.txt",
        "--also-save-output", f"results\\rows_inference_search_pad{pad}_rot{rot}_s{samp}_t{thresh}.csv",
        "--per-file-subdir", "--save-preprocessed", "results\\data\\preprocessed",
    ]
    if deskew:
        args.append("--deskew")
    return args


def parse_sequence(stdout: str) -> str | None:
    m = re.search(r"Распознанная последовательность:\s*(.+)", stdout)
    if not m:
        return None
    return m.group(1).strip()


def looks_like_two_rows(seq: str) -> bool:
    return bool(re.fullmatch(r"\d{5} \| \d{5}", seq))


def ensure_dirs():
    os.makedirs("results\\data", exist_ok=True)


def main():
    ensure_dirs()
    pads = [6, 8]
    rots = [8, 10, 12]
    samps = [9, 21, 25]
    threshes = [0.008, 0.012]
    deskews = [True]

    tried = 0
    for pad, rot, samp, thr, dk in itertools.product(pads, rots, samps, threshes, deskews):
        cmd = build_cmd(pad, rot, samp, thr, dk)
        res = subprocess.run(cmd, capture_output=True, text=True)
        stdout = res.stdout + "\n" + res.stderr
        seq = parse_sequence(stdout) or ""
        tried += 1
        print(f"[{tried}] pad={pad} rot={rot} samp={samp} thresh={thr} deskew={dk} -> {seq}")
        if seq == TARGET:
            print("SUCCESS: Found exact match!")
            print("Command:")
            print(" ", " ".join(cmd))
            return 0
        # Prefer valid two-row outputs; if not valid format, skip
        if not looks_like_two_rows(seq):
            continue
    print("FAILED: No combination produced the exact target.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())