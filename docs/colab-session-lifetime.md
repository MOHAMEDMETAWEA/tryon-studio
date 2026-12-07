# A free Colab runtime does not survive a disconnect

Measured on 7 Dec 2026, twice in one afternoon.

- 17:16 a T4 session was left with `/content/tryon-studio`, the micromamba Python
  3.11 venv at `/content/py311` and the FASHN weights in place. The browser lease
  was released.
- 17:18 the same notebook was reopened and reconnected to that session: the files
  were all there and the two 576x768 renders were pulled out of it.
- 17:41 a second session (a fresh lease, same notebook) died during the pip
  install stage; the toolbar went back to **Reconnect**.
- 18:15 the next lease opened the notebook and got a **fresh** runtime:
  `/content/tryon-studio: No such file or directory`. No repo, no venv, no torch,
  no weights.

So the venv is not a cache you can rely on across sessions. Any run that renders
must budget for the build:

| step | measured |
| --- | --- |
| micromamba env + pip install (first run in a session) | ~16 min |
| weights download | included above |
| one 576x768 render, 30 steps, T4 | 7.4 min |
| one 768x1024 render, 30 steps, T4 | not measured yet |

A 768x1024 measurement therefore needs one session of roughly 30 minutes: build,
then render. Asking for a 20-minute window without the build stage only works if
the session that holds the venv is still alive, and nothing guarantees that.
