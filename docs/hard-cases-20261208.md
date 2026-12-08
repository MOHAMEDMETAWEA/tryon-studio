# The cases that break it (8 December 2026)

Four cases the owner named as the ones that break any try-on system, run on the
composite engine and looked at rather than scored.

| case | render | seconds | what the picture shows |
| --- | --- | --- | --- |
| two people in frame | pass | 1.25 | the garment landed on the left person only; the right person is untouched. The engine's own check still said `pass`. |
| jacket over an existing blouse | pass | 0.85 | the jacket is pasted across the torso and the blouse underneath disappears; the person's arm sits behind the paste. |
| person already wearing a black top, black top requested | unverified | 0.56 | the pasted top carries a visible pale outline against the person's own black top. |
| garment photographed on a model | pass | 0.71 | the whole on-model garment is pasted, including the model's hand inside the sleeve. |

The contact sheet is `hard-cases.png` next to this file's owner copy; every one of
these four is a picture a customer would reject, and three of them passed the
engine's mechanical verification.

## What this changes

* A frame with more than one face is now called out by the input gate
  (`inputs.assess_person`, check `one-person`). The engine dresses one person and
  says nothing about the other, so the gate has to say it.
* A garment photographed on a model cannot be used as a flat-lay input: the model's
  own hands and body come with it. The request already carries `garment_photo_type`,
  and this is the case that shows why the distinction matters.
* "Already wearing the same garment" is the low-contrast case: the paste has no edge
  to hide behind, so the outline shows. It is the honest worst case for a composite.

None of these is fixed here. They are recorded so nobody has to discover them again,
and so the video can show them as they are.
