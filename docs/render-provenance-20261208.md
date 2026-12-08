# Where each gallery render came from (checked 8 December 2026)

The page lists ten renders with a time in seconds. The times are real, but they were
not all measured on the same machine, and for six of them the machine was never
recorded. That matters the moment anyone compares the numbers, so it is written here
per row rather than implied by a single sentence.

| render | seconds | machine | where it is recorded |
| --- | --- | --- | --- |
| t-shirt | 27.1 | ZeroGPU Space (`fashn-ai/fashn-vton-1.5`, `zero-a10g`) | `docs/fashn-space-run.log`, first line |
| trousers | 10.8 | ZeroGPU Space, same session, warm | same log, second line |
| dress | 445.8 | free Colab Tesla T4, parser-free path | `docs/t4-remaining-pairs-20261207.md` |
| woman-tee | 434.6 | free Colab Tesla T4, same session | same file |
| blazer (jacket pair) | 23.2 | ZeroGPU Space, through `SpaceBackend` with a token | `/downloads/fashn-space/api.log`: "connected with token / OK jacket 23.2s steps=30" |
| sweatshirt | 10.6 | same run, same Space | same log, second line |
| formal-shirt | 11.9 | ZeroGPU Space, same client (`*-api.png`) | the file `/downloads/fashn-space/formal-shirt-api.png` exists from the same 6 Dec session |
| checked-shirt | 26.6 | same | `/downloads/fashn-space/checked-shirt.png` |
| heavyset-blazer | 10.7 | same | `/downloads/fashn-space/heavyset-jacket.png` |
| heavyset-tee | 27.8 | same | `/downloads/fashn-space/heavyset-tee.png` |

The six below the first two were produced through `SpaceBackend` in
`src/tryon_studio/queue_render.py`, whose `SPACE` is `fashn-ai/fashn-vton-1.5`. The Hub
API reports that Space's hardware as `{"current": "zero-a10g", "requested": "zero-a10g"}`
(checked 8 December 2026). Their own logs print the seconds and not the machine, so the
machine is established by the client, the Space and its hardware, not by a line in the
log that names a GPU. A future render should print the hardware itself; that is the
change this page is asking for.

## What can and cannot be said

* Eight of the ten went through the same ZeroGPU Space (`zero-a10g`), two of them in a
  run whose log names the Space and two more in a token-authenticated API run; the
  remaining four are files from the same 6 December session. A third call in the first
  session was refused: "You have exceeded your ZeroGPU runs limit".
* Two are documented free Colab T4 runs, about 7.4 minutes each. The same file warns
  that the session's own full-size PNGs were lost with the runtime; the files served by
  the page are full-size 576x768 (`app/gallery-real/dress.png`, `woman-tee.png`), so the
  copies that matter are on disk, and how they were carried over is not recorded.
* The Space's returned time is wall clock and includes any ZeroGPU queue wait; the log
  does not separate the queue from the compute, so no row claims it does.
* The four documented rows are on different hardware, so their times are not
  comparable with each other. A 10.8 s render and a 445.8 s render differ because the
  cards differ, not because one waited in a longer queue.

Any page or video that puts all ten times in one column has to say this next to them,
or the column is misleading.
