# find_bikes

Finds moments where a motorcycle approaches in your **helmet/action cam** footage, then
works out the matching moments in your **dashcam front and rear** footage so you can edit
all three angles together. It also cuts a short preview clip of each angle for every hit.

Everything runs locally on your computer. Nothing is uploaded and there is no per-use cost.

---

## What you need

- Windows 10/11 or macOS
- Python 3.12 recommended (3.11 to 3.13 also fine; very new versions may lack package support)
- An NVIDIA GPU is optional and makes detection much faster (Windows only, see below)
- About 3 GB of free disk space for the packages (PyTorch is large)

## Folder layout the script expects

```
friday\                  (any name; this is the folder you pass to the script)
|-- Camera01\            action cam files (.mp4 / .mov ...)
|-- video\
    |-- front\           dashcam front files
    |-- rear\            dashcam rear files
```

The action cam folder name can be changed with `--cam` (default `Camera01`).

---

## Setup: Windows

### 1. Check whether Python is installed

Open PowerShell (Win key, type `powershell`, Enter) and run:

```
py --version
python --version
```

If one prints something like `Python 3.12.x`, Python is installed. If both fail, or
`python` opens the Microsoft Store, install it.

### 2. Install Python

1. Download the 64-bit installer from <https://www.python.org/downloads/windows/>.
2. Pick Python 3.12.x.
3. On the first installer screen, tick **Add python.exe to PATH**, then click Install Now.
4. **Close PowerShell and open a new window**, otherwise it will not see the change.

If you have several Python versions, use the launcher to pick one, e.g. `py -3.12`
in place of `python` in every command below.

### 3. Install the packages

**With an NVIDIA GPU (fastest):** install the CUDA build of PyTorch *first*, then the rest.

```
nvidia-smi
```

That should print a table showing your card. If it does not, install the latest driver from
nvidia.com. You do NOT need the separate CUDA Toolkit; the PyTorch packages bundle what they need.

```
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install ultralytics opencv-python imageio-ffmpeg
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The last command should print `True` and your GPU name.

Notes:
- `cu128` works for Python 3.12. For very new Python versions (for example 3.15) the `cu128`
  index may have no packages. Try `cu132` or `cu130` instead, or use Python 3.12.
- If it prints `False` or says "Torch not compiled with CUDA enabled", you have the CPU build.
  Run `python -m pip uninstall -y torch torchvision` and repeat the first install command.

**Without an NVIDIA GPU:**

```
python -m pip install ultralytics opencv-python imageio-ffmpeg
```

It works but is slower.

---

## Setup: macOS

### 1. Check whether Python is installed

Open Terminal (Cmd+Space, type `terminal`, Enter) and run:

```
python3 --version
```

If it prints `Python 3.11` or newer, you can use it. If macOS offers to install the Command
Line Developer Tools, you can accept, but the Python it provides may be old.

### 2. Install Python (if needed)

Either:
- Download the macOS installer from <https://www.python.org/downloads/macos/> (3.12.x), or
- With Homebrew: `brew install python@3.12`

Then open a **new** Terminal window.

### 3. Create a virtual environment and install the packages

Recent macOS Python installs refuse system-wide `pip install` ("externally-managed-environment"),
so use a virtual environment. Run these in the folder where you saved `find_bikes.py`:

```
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ultralytics opencv-python imageio-ffmpeg
```

Each time you open a new Terminal, run `source venv/bin/activate` in that folder before using
the script. You will see `(venv)` at the start of the prompt when it is active.

The script currently runs detection on the CPU on a Mac. It works, but expect it to be
noticeably slower than on an NVIDIA GPU. Lower `--sample-fps` to 1 to speed it up.

Mac paths use forward slashes, e.g. `"/Users/you/Videos/friday"`.

---

## Using it

Run from the folder that contains `find_bikes.py`. On Mac, use `python3` if `python` is not
found, and forward-slash paths.

### Step 1 (optional): check the file times

```
python find_bikes.py "D:\path\to\friday" --calibrate
```

Prints each file's start time for the action cam, dashcam front and dashcam rear. Nothing is
saved. To save the output: add `> calibrate.txt` to the end of the command.

### Step 2: try it without cutting clips

```
python find_bikes.py "D:\path\to\friday" --auto-sync --no-clips
```

`--auto-sync` ignores the action cam clock. It also scans the dashcam **front** footage for
approaching bikes, then finds the time offset that makes the most events line up between the
two cameras. It prints something like:

```
auto-sync: offset +3601.5s (+1.00 h), 5 of 7 action events matched
```

An offset close to a whole hour usually means daylight saving time on one device.

Tip: for the first run, copy one or two short action cam clips and the dashcam files from the
same time into a test folder with the same layout.

### Step 3: run it for real

```
python find_bikes.py "D:\path\to\friday" --auto-sync
```

Detections are cached, so this second run does not rescan the videos.

### If you already know the clock offset

Skip `--auto-sync` and give the offset in seconds to ADD to the action cam clock:

```
python find_bikes.py "D:\path\to\friday" --shift 3600
python find_bikes.py "D:\path\to\friday" --shift -3600
```

---

## Output

Everything is written to a `bike_events` folder inside the folder you passed in:

| File | Contents |
|---|---|
| `events.csv` | One row per hit: action cam file and time, matching front and rear dashcam file and time |
| `event001_action.mp4`, `event001_front.mp4`, `event001_rear.mp4` | 12-second preview clips (3 seconds before the hit) per angle; `event002...` and so on |
| `detect_cache.json` | Saved detections so reruns are fast. Safe to delete |

Times in `events.csv` are `hh:mm:ss` offsets into each file, so you can open that file in
VLC/your editor and jump straight there.

---

## Options

| Option | Default | What it does |
|---|---|---|
| `--cam NAME` | `Camera01` | Action cam folder name |
| `--calibrate` | off | Only list file start times |
| `--auto-sync` | off | Find the clock offset by matching bike events |
| `--sync-tol SEC` | 4 | How close events must be to count as a match |
| `--shift SEC` | 0 | Manual offset added to the action cam clock |
| `--no-clips` | off | Skip cutting preview clips |
| `--pre SEC` / `--len SEC` | 3 / 12 | Clip start before the hit, and clip length |
| `--sample-fps N` | 2 | Frames analysed per second (lower is faster) |
| `--conf X` | 0.45 | Detection confidence; lower finds more but adds false positives |
| `--min-peak X` | 0.01 | Bike must fill at least this fraction of the frame (0.01 = 1%) |
| `--grow X` | 2.0 | Bike must grow at least this much in size, i.e. be approaching |
| `--model FILE` | `yolov8s.pt` | Detection model; `yolov8m.pt` is slower and more accurate |
| `--imgsz N` | 960 | Detection image size; larger helps with far-away bikes |
| `--action-mtime`, `--dash-mtime` | `end` | Whether the file's modified time is the recording end or start |
| `--action-name-time` | off | Read the action cam start time from its filename |

---

## Tuning

- **Too many cars flagged:** raise `--conf` to 0.55, raise `--min-peak` to 0.02, or use
  `--model yolov8m.pt`.
- **Missing real bikes:** lower `--conf` to 0.35 or `--min-peak` to 0.005.
- **Auto-sync fails** (fewer than 2 matching events): loosen detection as above, try
  `--sync-tol 8`, or set `--shift` by hand.

## How it works (briefly)

1. Samples the action cam video a couple of times per second and runs a YOLO object detector
   looking for motorcycles. Detections covered by a more confident car, truck or bus are
   discarded.
2. Groups detections into events and keeps the ones where the bike gets much bigger in frame
   (approaching).
3. Finds the same kind of events in the dashcam front footage and picks the time offset that
   lines the two lists up best.
4. Uses that offset to find the matching front and rear file and position, and cuts clips.

## Limitations

- It assumes one fixed clock offset for the whole set of files. If a camera clock drifts, run
  one ride at a time.
- Front and rear dashcam files are assumed to share the same clock (the same device).
- Dashcam times come from the filenames (e.g. `20261128_150300`), or file modified time if
  there is no timestamp in the name. The on-screen burned-in time is not read.
- Detection can still mistake other vehicles for motorcycles or miss distant bikes.

## Troubleshooting

| Problem | Fix |
|---|---|
| `pip` is not recognized | Use `python -m pip ...` instead of `pip ...`. If `python` also fails, Python is not installed or not on PATH; reinstall and tick **Add python.exe to PATH** |
| `--index-url option requires 1 argument` | The command was cut in half; copy the whole line |
| `No matching distribution found` for torch | No packages exist for your Python version on that index. Use Python 3.12, or try another CUDA index (`cu130`/`cu132`) |
| `Torch not compiled with CUDA enabled` | You have the CPU build; uninstall `torch torchvision` and reinstall from the CUDA index |
| `SSL: RECORD_LAYER_FAILURE` or a download drops | Network hiccup during the large download. Rerun with `--retries 10 --timeout 120`, pause any VPN/antivirus web shield, and try again |
| `externally-managed-environment` (Mac) | Use the virtual environment steps above |
| Everything is very slow | Check the GPU is detected (Windows), lower `--sample-fps` to 1, or process fewer files at a time |
| Clips are a few seconds off | Clock drift; run one ride at a time, or fine-tune with `--shift` |
