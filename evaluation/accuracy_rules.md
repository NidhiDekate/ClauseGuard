# Rules for the accuracy work

Written on December 26, 2026, before any of the new ideas was tested.

The goals, on the 9 practice documents:

- Extra flags: 40 or fewer of the 133 paragraphs that the experts did not mark. Today it is 60.
- Unfair paragraphs caught: 121 or more of 133. Today it is 121.
- Explanations that are not fully true: 1 in 20 or fewer. Today an AI model counted 11 of 43.
- Added on December 26, after Legal-BERT try 1 and before idea B: keep at least 18 of the 21
  extra flags that I want. Legal-BERT showed that fewer flags can also mean losing good warnings.

I test four ideas on the same paragraphs: better rules, similar examples, a small trained
model, and scores with a learned cutoff. Then the best ones together.

- Each idea gets three tries at most.
- When an idea is tested on a document, it never sees an answer from that same document. This
  is also true for the answers people gave about "warn me" or "normal".
- If no idea reaches the goals, the app does not change.
- 10 documents are locked for one last exam. The new version and today's version both run on
  them one time, and I publish the result, good or bad.
- The hard limit is $15: $12 for this work and $3 for the lease test.
