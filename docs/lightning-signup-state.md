# Lightning AI: where the signup stopped, 7 December 2026

The owner picked Lightning AI's free tier as the serving route (50 free GPU hours,
no card). The account could not be created today, and this file records exactly
where it stopped so the next attempt starts from the right place instead of
repeating the day.

## What was tried, in order

| attempt | what happened |
| --- | --- |
| magic link to `mm3796703@gmail.com`, 15:56, 15:58, 16:20 | the page accepted each request and said "Check your email to log in"; no email arrived, in the inbox, All Mail, spam or Promotions |
| magic link to `mohamedmostafametawea@gmail.com`, 16:21 | same: accepted, nothing delivered |
| Google sign-in | reached the account chooser signed in as `mohamedmostafametawea1@gmail.com`, then Google asked for a device prompt on the owner's iPhone. "More ways to verify" offered only that same prompt |
| GitHub sign-in | the stored login filled and GitHub asked for a 2FA code; the vault holds no authenticator key for that account |

Gmail itself was working throughout: an unrelated email from 16:03 synced at the
same minute, so the missing mail is on Lightning's side, not a sync delay.

## What unblocks it, in order of least work for the owner

1. He opens the Lightning email on his phone and opens the link (or forwards it),
   or he taps "Yes" on the Google prompt that was sent to his iPhone.
2. He reads the six-digit GitHub 2FA code from his authenticator app once; after
   that the session is saved and the signup finishes without him.
3. He already has a Lightning account under another address and tells us which.

## What is already established about the route

From `https://lightning.ai/docs/platform/build/ai-studio/deploy-on-public-ports`:
a Studio can expose a public port as an API with token authentication, and can run
serverless, sleeping when idle and waking on the next request. That is the shape
the site needs: the page posts a pair to the Studio's endpoint, the Studio renders
on its GPU and returns the image.

Two numbers to confirm on the account page the moment there is one: the free tier
is advertised as **50 GPU hours** on `lightning.ai/pricing` and as **80 free GPU
hours** on the sign-in page. Which one the account actually gets is not settled
here, and no capacity planning should use either figure until it is.

No account, no card, no spending, and nothing was sent to any brand or the owner.

## Rule learned on 8 December 2026: cancelling an attempt does not undo the grant

At 17:21:44 a Google OAuth grant for Lightning AI was recorded on the owner's Google
account. The sign-in attempt was abandoned fifteen seconds later, when the owner
called it off. Abandoning the attempt did not remove the grant: an OAuth consent that
completes is a standing permission on the account until it is revoked at
`https://myaccount.google.com/permissions`.

So the sequence for any sign-in attempt that reaches a consent screen is:

1. cancel the attempt, and
2. **revoke the grant it created**, by name, and read the permissions page afterwards
   to confirm it is gone.

The second step is not optional and it is not covered by the first. Any future attempt
that gets as far as a consent screen owes both.
