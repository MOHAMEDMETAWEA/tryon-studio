# Verifying a deploy

Two different questions, two different sources. Answering the first does not
answer the second.

## 1. Which commit is live

Render dashboard -> the service -> Deploys. Check the commit SHA and the status:
`Live` on the commit you merged. A build log says what was built; it does not
say what is serving requests.

## 2. What is actually serving

Read the route itself, in a browser, against the public URL. A response body is
the only evidence that the code you merged is the code answering.

## A cached fetch is not evidence about a deploy

An HTTP fetch can return the previous response for minutes after a deploy is
already `Live`. On 2026-12-13 `/health` still returned `{"ok":true}` about seven
minutes after the dashboard showed the new commit deployed and serving, because
the fetch was cached.

So when a fetch shows the old body, that is a question, not an answer:

1. Check the dashboard: is the new commit `Live`?
2. Read the route in a browser and compare.
3. Only then decide whether the deploy failed.

Seven minutes of a wrong conclusion is cheap. Concluding a deploy failed and
re-deploying over a good one is not.
