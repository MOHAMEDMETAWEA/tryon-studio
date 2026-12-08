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
| blazer | 23.2 | **not recorded** | `app/gallery-real/index.json` holds only the number |
| formal-shirt | 11.9 | **not recorded** | same |
| sweatshirt | 10.6 | **not recorded** | same |
| checked-shirt | 26.6 | **not recorded** | same |
| heavyset-blazer | 10.7 | **not recorded** | same |
| heavyset-tee | 27.8 | **not recorded** | same |

## What can and cannot be said

* Two of the ten are documented ZeroGPU Space runs. A third call in that session was
  refused: "You have exceeded your ZeroGPU runs limit".
* Two are documented free Colab T4 runs, about 7.4 minutes each. The same file warns
  that the session's own full-size PNGs were lost with the runtime; the files served by
  the page are full-size 576x768 (`app/gallery-real/dress.png`, `woman-tee.png`), so the
  copies that matter are on disk, and how they were carried over is not recorded.
* Six have a measured time and no recorded machine. They sit in the same range as the
  two ZeroGPU runs, which is a resemblance, not evidence. They are marked unrecorded
  rather than attributed.
* The four documented rows are on different hardware, so their times are not
  comparable with each other. A 10.8 s render and a 445.8 s render differ because the
  cards differ, not because one waited in a longer queue.

Any page or video that puts all ten times in one column has to say this next to them,
or the column is misleading.
