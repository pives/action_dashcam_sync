#!/usr/bin/env python3
"""
find_bikes.py - find approaching motorcycles in helmet-cam footage and locate the
matching moments in the dashcam front/rear files.

Folder layout expected:
  <root>/Camera01/*.mp4          (action cam)
  <root>/video/front/*.mp4       (dashcam front)
  <root>/video/rear/*.mp4        (dashcam rear)

Step 1:  python find_bikes.py "C:\\path\\to\\friday" --calibrate
Step 2:  python find_bikes.py "C:\\path\\to\\friday" --auto-sync
         (--auto-sync ignores the action cam clock: it also scans the dashcam FRONT
          footage for approaching bikes and finds the time offset that lines up most
          events. Or use --shift SECONDS if you already know the offset.)
"""
import argparse, csv, json, re, subprocess, sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2

VID = {".mp4", ".mov", ".mkv", ".avi", ".ts", ".m4v"}
TS_RE = re.compile(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})[-_ T]?(\d{2})[-_]?(\d{2})[-_]?(\d{2})")


def duration(p):
    cap = cv2.VideoCapture(str(p))
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    f = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()
    return n / f if n > 0 else 0.0


def start_time(p, dur, mtime_is, use_name):
    if use_name:
        m = TS_RE.search(p.stem)
        if m:
            try:
                return datetime(*map(int, m.groups()))
            except ValueError:
                pass
    mt = datetime.fromtimestamp(p.stat().st_mtime)
    return mt - timedelta(seconds=dur) if mtime_is == "end" else mt


def scan(folder, mtime_is, use_name):
    out = []
    if not folder.exists():
        print(f"!! folder not found: {folder}")
        return out
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() in VID:
            d = duration(p)
            out.append((start_time(p, d, mtime_is, use_name), d, p))
    return sorted(out)


def locate(files, t):
    for s, d, p in files:
        if s <= t < s + timedelta(seconds=d):
            return p, (t - s).total_seconds()
    return None, None


def hms(sec):
    sec = max(0, int(sec))
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def detect(path, model, sample_fps, conf, imgsz):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(fps / sample_fps))
    i, hits = 0, []
    while cap.grab():  # grab() skips decoding-to-array cost for unsampled frames
        if i % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                # COCO classes: 2 car, 3 motorcycle, 5 bus, 7 truck
                r = model(frame, classes=[2, 3, 5, 7], conf=conf, imgsz=imgsz, verbose=False)[0]
                bikes, others = [], []
                for b in r.boxes:
                    x1, y1, x2, y2 = b.xyxy[0].tolist()
                    item = (x1, y1, x2, y2, float(b.conf[0]))
                    (bikes if int(b.cls[0]) == 3 else others).append(item)
                areas = []
                for x1, y1, x2, y2, cf in bikes:
                    barea = max((x2 - x1) * (y2 - y1), 1e-9)
                    mistaken = False
                    for ox1, oy1, ox2, oy2, ocf in others:
                        iw = min(x2, ox2) - max(x1, ox1)
                        ih = min(y2, oy2) - max(y1, oy1)
                        if iw > 0 and ih > 0 and iw * ih / barea > 0.6 and ocf >= cf:
                            mistaken = True  # a more confident car/truck box covers it
                            break
                    if not mistaken:
                        areas.append(barea)
                if areas:
                    hits.append((i / fps, max(areas) / (frame.shape[0] * frame.shape[1])))
        i += 1
    cap.release()
    return hits


def cached_detect(path, model, a, cache, cache_path):
    key = f"{path}|{path.stat().st_mtime}|{a.model}|{a.conf}|{a.imgsz}|{a.sample_fps}"
    if key not in cache:
        print(f"scanning {path.name} ...", flush=True)
        cache[key] = detect(path, model, a.sample_fps, a.conf, a.imgsz)
        cache_path.write_text(json.dumps(cache))  # lets reruns skip finished files
    return [tuple(h) for h in cache[key]]


def events(hits, gap, grow, min_peak):
    groups, cur = [], []
    for h in hits:
        if cur and h[0] - cur[-1][0] > gap:
            groups.append(cur)
            cur = []
        cur.append(h)
    if cur:
        groups.append(cur)
    out = []
    for g in groups:
        if len(g) < 3:
            continue
        first = sum(a for _, a in g[:2]) / 2
        peak = max(a for _, a in g)
        if peak >= min_peak and peak / max(first, 1e-9) >= grow:  # big enough and growing
            out.append((g[0][0], peak / max(first, 1e-9)))
    return out


def anchor_shift(spec, action_all):
    """spec 'FILENAME_PART@MM:SS=HH:MM:SS' -> (seconds to ADD to the action-cam clock, file name).
    Meaning: that moment in that action file is the same real moment as dashcam clock HH:MM:SS."""
    m = re.fullmatch(r"(.+?)@(?:(\d+):)?(\d+):(\d+)=(\d+):(\d+):(\d+)", spec.strip())
    if not m:
        sys.exit(f"bad --anchor '{spec}'. Use FILE@MM:SS=HH:MM:SS, e.g. PRO_VID_20261127_143100@0:09=17:53:32")
    name, h, mi, s, dh, dm, ds = m.groups()
    at = int(h or 0) * 3600 + int(mi) * 60 + int(s)
    hits = [(st, p) for st, d, p in action_all if name.lower() in p.name.lower()]
    if len(hits) != 1:
        sys.exit(f"--anchor file part '{name}' matched {len(hits)} action files; use a more specific name")
    st, p = hits[0]
    act = st + timedelta(seconds=at)
    dash = act.replace(hour=int(dh), minute=int(dm), second=int(ds), microsecond=0)  # same DAY
    return (dash - act).total_seconds(), p.name


def best_offset(a_times, d_times, tol, max_off):
    """Offset (seconds) to ADD to action-cam times so the most events match dashcam events."""
    best, best_key = None, (0, 0.0)
    for off in {round(d - a) for a in a_times for d in d_times if abs(d - a) <= max_off}:
        matched, err, resid = 0, 0.0, []
        for a in a_times:
            m = min(d_times, key=lambda d: abs(d - (a + off)))
            e = m - (a + off)
            if abs(e) <= tol:
                matched += 1
                err += abs(e)
                resid.append(e)
        key = (matched, -err)
        if key > best_key:
            best_key, best = key, (off + sum(resid) / len(resid), matched)
    return best  # (offset_seconds, matched_count) or None


def cut(ffmpeg, src, ss, length, dst):
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-ss", f"{max(ss, 0):.2f}",
                    "-i", str(src), "-t", str(length), "-c:v", "libx264",
                    "-preset", "veryfast", "-crf", "23", "-c:a", "aac", str(dst)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--cam", default="Camera01")
    ap.add_argument("--calibrate", action="store_true", help="just list each file's start time")
    ap.add_argument("--auto-sync", action="store_true",
                    help="find the action-cam/dashcam clock offset by matching bike events")
    ap.add_argument("--sync-tol", type=float, default=4.0, help="seconds allowed when matching events")
    ap.add_argument("--sample-fps", type=float, default=2.0)
    ap.add_argument("--conf", type=float, default=0.45)
    ap.add_argument("--model", default="yolov8s.pt", help="try yolov8m.pt for even fewer mistakes")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--min-peak", type=float, default=0.01,
                    help="bike must reach this fraction of the frame area (0.01 = 1%%)")
    ap.add_argument("--grow", type=float, default=2.0, help="min size growth to count as approaching")
    ap.add_argument("--pre", type=float, default=3.0, help="seconds before hit in clips")
    ap.add_argument("--len", type=float, default=12.0, help="clip length seconds")
    ap.add_argument("--action-mtime", choices=["end", "start"], default="end")
    ap.add_argument("--dash-mtime", choices=["end", "start"], default="end")
    ap.add_argument("--action-name-time", action=argparse.BooleanOptionalAction, default=True,
                    help="read action cam start time from its filename (default on; --no-action-name-time to use file dates)")
    ap.add_argument("--anchor", action="append", default=[],
                    help="known sync point FILE@MM:SS=HH:MM:SS (action file, time into it, dashcam clock). "
                         "Repeat to check drift: the first sets the offset, others report their deviation")
    ap.add_argument("--exclude", default="LRV",
                    help="comma list of text; action files whose name contains it are skipped (default LRV proxies)")
    ap.add_argument("--max-offset-hours", type=float, default=12.0,
                    help="auto-sync never considers offsets larger than this")
    ap.add_argument("--shift", type=float, default=0.0, help="seconds to ADD to action cam clock to match dashcam")
    ap.add_argument("--no-clips", action="store_true")
    a = ap.parse_args()

    root = Path(a.root)
    action_all = scan(root / a.cam, a.action_mtime, a.action_name_time)
    excl = [x.strip().lower() for x in a.exclude.split(",") if x.strip()]
    action = [x for x in action_all if not any(e in x[2].name.lower() for e in excl)]
    front = scan(root / "video" / "front", a.dash_mtime, True)
    rear = scan(root / "video" / "rear", a.dash_mtime, True)

    if a.calibrate:
        for label, files in (("ACTION", action), ("FRONT", front), ("REAR", rear)):
            print(f"\n== {label} ==")
            for s, d, p in files:
                print(f"{s:%Y-%m-%d %H:%M:%S}  {d:7.1f}s  {p.name}")
        print("\nIf the lists don't overlap, use --auto-sync or --shift.")
        return

    from ultralytics import YOLO
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    model = YOLO(a.model)

    outdir = root / "bike_events"
    outdir.mkdir(exist_ok=True)
    cache_path = outdir / "detect_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    # 1) approaching-bike events on the action cam (raw action clock, seconds since epoch)
    a_events = []  # (file, t_in_file, raw_epoch)
    for s, d, p in action:
        for t, ratio in events(cached_detect(p, model, a, cache, cache_path),
                               gap=5.0, grow=a.grow, min_peak=a.min_peak):
            a_events.append((p, t, (s + timedelta(seconds=t)).timestamp(), ratio))

    shift = a.shift
    if a.anchor:
        anchors = [anchor_shift(s, action_all) for s in a.anchor]
        shift = anchors[0][0]
        print(f"\nanchor 1 ({anchors[0][1]}): shift {shift:+.1f}s ({shift / 3600:+.3f} h)")
        for i, (off, nm) in enumerate(anchors[1:], 2):
            print(f"anchor {i} ({nm}): shift {off:+.1f}s -> differs from anchor 1 by {off - shift:+.1f}s (drift/naming check)")
    elif a.auto_sync:
        d_times = []
        for s, d, p in front:
            for t, _ in events(cached_detect(p, model, a, cache, cache_path),
                               gap=5.0, grow=a.grow, min_peak=a.min_peak):
                d_times.append((s + timedelta(seconds=t)).timestamp())
        print(f"\nauto-sync: {len(a_events)} action events, {len(d_times)} dashcam-front events")
        res = best_offset([e[2] for e in a_events], d_times, a.sync_tol, a.max_offset_hours * 3600) if a_events and d_times else None
        if res and res[1] >= 2:
            shift = res[0]
            print(f"auto-sync: offset {shift:+.1f}s ({shift / 3600:+.2f} h), "
                  f"{res[1]} of {len(a_events)} action events matched")
        else:
            print("auto-sync FAILED (fewer than 2 matching events). Using --shift value "
                  f"({a.shift}). Try --conf 0.35, a larger --sync-tol, or set --shift by hand.")

    # 2) map each event onto dashcam files and cut clips
    rows, n = [], 0
    for p, t, raw, ratio in a_events:
        n += 1
        wall = datetime.fromtimestamp(raw + shift)
        fp, fo = locate(front, wall)
        rp, ro = locate(rear, wall)
        rows.append([n, p.name, hms(t), f"{wall:%Y-%m-%d %H:%M:%S}", f"{ratio:.1f}",
                     fp.name if fp else "", hms(fo) if fp else "",
                     rp.name if rp else "", hms(ro) if rp else ""])
        print(f"  #{n} {p.name} @ {hms(t)}  front: {fp.name if fp else '-'} @ {hms(fo) if fp else '-'}")
        if not a.no_clips:
            cut(ffmpeg, p, t - a.pre, a.len, outdir / f"event{n:03d}_action.mp4")
            if fp:
                cut(ffmpeg, fp, fo - a.pre, a.len, outdir / f"event{n:03d}_front.mp4")
            if rp:
                cut(ffmpeg, rp, ro - a.pre, a.len, outdir / f"event{n:03d}_rear.mp4")

    with open(outdir / "events.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["event", "action_file", "action_time", "dash_clock", "growth",
                    "front_file", "front_time", "rear_file", "rear_time"])
        w.writerows(rows)
    print(f"\nDone: {n} events -> {outdir}  (applied shift {shift:+.1f}s)")


if __name__ == "__main__":
    sys.exit(main())
