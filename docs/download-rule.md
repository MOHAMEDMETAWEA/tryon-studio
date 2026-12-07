# Rule: a render is downloaded before its lease is released

A Colab runtime's filesystem dies with the session. On 7 Dec 2026 two finished
renders were lost that way: the lease was released while the only copy of the
576x768 PNGs sat in `/content/tryon-colab/`, and all that survived were the
`THUMBNAIL_B64` JPEGs printed into the notebook output (432x576, recompressed).

From now on:

1. Every image a run produces is copied out to `/downloads` **before** the lease
   is released - full size, not the thumbnail.
2. The copy happens as soon as the image exists, not at the end of the session.
3. If the lease must be released in a hurry, the download still goes first. A
   minute of lease time is cheaper than a lost render.

How to get bytes out of a Colab runtime (the UI cell editor is unreliable when
driven remotely, so the code is committed instead of typed):

- commit the fetching cells to `notebooks/colab-next.ipynb` in the repo,
- open `https://colab.research.google.com/github/MOHAMEDMETAWEA/tryon-studio/blob/main/notebooks/colab-next.ipynb`,
  accept the "not authored by Google" dialog, press **Run all**,
- the notebook prints `CHK <image> <chunk> <base64>` lines; read them out of the
  page in 200 kB slices and reassemble.
