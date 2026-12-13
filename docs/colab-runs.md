# Running a GPU job on Colab

The procedure, in order. Step 1 is not optional and it is not a tip: skipping it
is how two runs in a row produced nothing while the GPU sat idle.

## 1. Fresh notebook, one empty cell, verified

Before any script is uploaded or any cell is filled:

1. Open a **new** notebook (`colab.research.google.com` -> New notebook). Do not
   reuse the notebook from the last run; its cells keep their old contents and
   its refs point at cells you are not looking at.
2. Confirm the first cell is genuinely empty, and type `print(1)` into it.
3. Run it and read the `1` in the output.

If step 3 does not show a `1`, stop and fix the cell before doing anything else.

Why: filling a cell and clicking "run" are two separate actions, and in a
reused notebook both can land on a different cell than the one you filled. A
keystroke fill appends to whatever text is already in the cell, so a cell that
looks empty can silently become `...read())import glob;...` and fail with a
syntax error. And the run button you click belongs to a cell, not to your text:
in a notebook with several cells, the wrong one runs and the kernel looks idle
afterwards with no error to explain it.

## 2. Upload the script, do not paste it

Upload the `.py` through the file browser (`Upload to session storage`). The
file lands in `/content` with a numeric prefix (`1-job.py`, `8-run6.py`), so
locate it by glob, never by a hardcoded path:

```python
import glob
exec(open(sorted(glob.glob('/content/*job.py'))[-1]).read())
```

Uploading also raises a "files will be deleted when this runtime terminates"
warning dialog that blocks the page. Dismiss it before touching the notebook.

## 3. Free the GPU before loading a second model

A Colab kernel outlives your browser session. If a model from an earlier run is
still resident, the next pipeline load dies in ONNX with
`Failed to allocate memory for requested buffer`, or later in sampling with
`CUDA out of memory`. Clear it first:

```python
import gc, torch
globals().pop('model', None)
gc.collect(); torch.cuda.empty_cache()
print(round(torch.cuda.mem_get_info()[0] / 1e9, 2))
```

If free memory is far below the card's total, restart the session rather than
hoping: `Commands` -> `Restart session` keeps `/content` and gives you a clean
device. Restarting is cheaper than a failed render.

## 4. Getting files back out

`files.download` has no reachable download directory on a browser lease, so a
browser download cannot be retrieved. Drive mounts work but can hang or fail
with `mount failed`, and they interrupt the kernel while a consent dialog waits.

The route that always works is to print base64 into the cell output and read it
back out of the page:

```python
import base64, io
from PIL import Image
b = io.BytesIO()
Image.open('/content/out.jpg').save(b, 'JPEG', quality=88)
print('B64_out ' + base64.b64encode(b.getvalue()).decode())
```

Read it with `pre.textContent`, **not** `innerText`: `innerText` loses a
character or two on very long lines and the base64 then decodes to a truncated
file. Slice in chunks of about 25k characters and check the decoded length is a
multiple of 4 before decoding.

## 5. Record what the run cost

Every number carries its session. A cell timed in one session is not comparable
with a cell timed in another, so state the session alongside the seconds, and
never subtract one from the other to explain a difference.
