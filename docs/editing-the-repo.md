# Editing this repository through the browser

Written 19 December 2026, after three failed attempts to change one file. Read
this before touching a file on GitHub's web interface.

## The upload page renames instead of replacing

If a file with the same name already exists in the target directory, the upload
page does **not** replace it. It stores the new file as `name (2).ext`, then
`name (3).ext`, and so on, and the commit then adds a junk file while the real
one stays untouched.

This was verified three times on 19 December: uploading `api.py` to
`src/tryon_studio/` produced `api (2).py`, `api (3).py` and `api (4).py`, on a
fresh page and on a brand-new tab. The same thing happened to `kiosk.html` and
`api.py` on 18 December, where two merges "succeeded" and changed nothing.

### The safe order for changing an existing file

1. Open the file, use the kebab menu, Delete file, commit.
2. In the same minute, upload the new version. With the name free, it keeps its
   own name.
3. Commit, then fetch the file back and compare its size with the local copy.
   "The commit succeeded" proves nothing.

Between steps 1 and 2 the repository has no such file. A deploy that builds in
that gap ships without it. On 19 December the delete commit never reached a
running instance, but that was luck, not design: check `/health` after the
second commit, and redeploy if the API returns 500.

## The web editor truncates large files

Filling the file editor in bulk silently drops a contiguous chunk of anything
over roughly 5 KB. The commit looks fine and the file is wrong. Use the upload
route for anything that size or larger, and verify by fetching it back.

## Verify by reading, not by committing

Fetch the file after the commit and compare:
`https://raw.githubusercontent.com/MOHAMEDMETAWEA/tryon-studio/main/<path>`
or the contents API, which also reports the byte size. Two merges on 18 December
were reported as landed and had changed nothing at all.
