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

## Second look, try 3 of 3

Written on December 28, 2026, before the run of this try. The results of try 1 and try 2 were known.

What is new: the second look gets my own guide (`warning_guide.txt`) and all my answers as
examples, not only the similar ones. When the guide and an example do not agree, the example wins.
When it is not sure, the flag stays. The rest is the same as in try 2.

I thought again about 7 of my 129 answers, and they change from warn to normal: swfr3, tvx9c, k9t8q
and bpqp9 of the first page, and v8h96, z5h64 and bm7gs of the second. So there are 42 warn and 87
normal. I did this before I saw any result of this try.

The goals of this try. All three must be reached, and only the version with Legal-BERT counts:

- Unfair paragraphs caught: 121 or more of 133. Not changed.
- Extra flags: 40 or fewer of 133. Not changed.
- Warnings that I want: 15 or more of 17. It was 18 of 21. The reason: 4 of these 21 are among
  my changed answers and are normal now, so 17 are left. The old count, of 21, is shown next to it
  for information.

There is one result, and no second run to get a better one. Try 2 is counted again with my changed
answers, only to compare. That does not count as a pass. The two free checks, about whole
contracts and about groups of extra flags, are only to learn, and this test does not change after them.

## Sorting instead of removing

Written on December 28, 2026, before it was computed. It uses only the saved result of try 3, and
makes no call.

The idea: a flag that the second look of try 3 would have removed is not removed. It moves from
"read first" to "worth knowing". Every flag is still shown. The reason: try 3 lost 5 of the 17
warnings that I want and 10 unfair paragraphs, but it made the list much shorter.

The goals, on the 9 practice documents. As in try 3, only the version with Legal-BERT counts:

- a) Unfair paragraphs shown in either list: 121 or more of 133.
- b) Warnings that I want shown in either list: 17 of 17.
- c) Extra flags in "read first": 40 or fewer of 133.
- d) Unfair paragraphs in "read first": 121 or more of 133.
- e) The number of flags shown does not go down, so nothing is hidden.

To be honest about it: this test can not fail on accuracy, because nothing is removed. The result of
try 3 was known when these goals were written, 123 unfair and 34 extra that stay, so it was also
known that c and d pass. The question it answers is how long "read first" is. My guide was written
after I saw these documents, so only the exam on the 10 locked documents is fully fair.

## My guide in the main prompt (idea A, try 1 of 3)

Written on December 28, 2026, before any run of this try.

The idea: better rules. The prompt g3 is g2 with one more section, my guide (`warning_guide.txt`).
When the guide and a general rule disagree, the guide wins. Nothing else in the prompt changes. The
reason: a second look costs one more call for each flag, and one better prompt would cost almost
nothing more. The guide is the only thing it gets from me. It sees none of my 129 answers.

It rates the same 266 paragraphs of the 9 practice documents, with the same model, the same groups
and the same splitter as the saved answers of today. All three goals must be reached:

- Unfair paragraphs caught: 121 or more of 133.
- Extra flags: 40 or fewer of 133.
- Warnings that I want and that are still flagged: 15 or more of 17, with my changed answers.

There is one result, and no second run to get a better one. My guide was written after I saw these
documents, so only the exam on the 10 locked documents is fully fair.

## The normal customer is the judge

Written on December 29, 2026, before I answered the new page and before anything was scored with it.

The normal customer is now the judge, not the experts. The question is: would you want a warning
about this before you accept? The old tries still count as failed.

I answer about the 133 paragraphs that the experts marked. I also answer 20 of the 70 others again,
to see if I answer the same way. The page shows the checked explanation, and the original words
behind a link. When there is no good explanation, it shows the original words. It does not say
which paragraph is which, or what the app said.

Then the saved answers of g2 (today) and g3 (with my guide) are scored with my labels. No model is
called. There are two numbers for each:

- Caught: how many of the warnings I want it gives.
- Wanted: how many of its warnings I want.

How it is counted:

- A marked paragraph counts once, with my answer from the new page.
- The others count with my answer from the first page, and the 4 of these that I changed on
  December 28 stay changed. The 20 second answers only show if I answer the same way.
- 63 of the 133 others were never asked. So the 50 flags of g2 that I judged stand for all 60, and
  the 20 paragraphs without a flag stand for all 73.
- "I can't tell" is left out of both numbers and counted separately.
- The same numbers for the whole documents, with all 418 paragraphs that the experts did not mark,
  are shown too. They are an estimate, only to learn, and they do not decide.

g3 wins only if both are true, with the numbers not rounded:

- It catches at most 5 points fewer of the warnings I want than g2.
- At least 5 points more of its warnings are wanted than with g2.

Otherwise g2 stays. The winner is not published before a test on new documents.

## Page warn_me_3 was not scored, and g2 stays

Written on December 29, 2026.

I answered page warn_me_3, but it was not scored. The meaning of "warn me" changed while I answered
it, so the first answers and the last answers do not say the same thing. The choice between g2 and
g3 is dropped: g2 stays. What gets flagged does not change.

## Watch out, or good to know: one safety test

Written on December 29, 2026, before any run of this test.

The app now sorts everything it flags in an agreement that is not a lease. "Watch out" is one-sided:
it can take something from you or cost you, without fair notice, a limit or a choice. "Good to know"
is a normal rule, but it can cost you money, or there is something you must do. Nothing is hidden.
The danger is that something bad lands in "Good to know". `evaluation/sort_check.py` tests that.

It sorts the 181 paragraphs that g2 flags today in the 9 practice documents, from the saved answers,
with the new call of the app. One call for each document, as in the app.

The must-watch group: the flagged paragraphs that the experts marked as clearly unfair (level 3),
without the ones that are clearly unfair only because of the court (jurisdiction). These are 24.

The goal. Both must be reached:

- At least 9 in 10 of the must-watch group are in Watch out. That is 22 or more of 24.
- Watch out holds at most 6 in 10 of all flagged paragraphs. That is 108 or fewer of 181.

A reply that can not be used counts as in the app: all flags of that document are Watch out. A call
that fails is not a result, and the same command asks again. There is one result, and no second run to
get a better one.

## The four flags against the version before them

Written on December 29, 2026, before the run of `evaluation/sort_check.py --old`.

The four flags did not reach their goal: 21 of 24. The version before them was never measured, so
this compares them. The old picker gets the same 181 flagged paragraphs in the same 9 documents, and
the same 24 must-watch ones are counted.

- If the old picker keeps 21 or more in "read first", the old version is published.
- If it keeps 20 or fewer, the four flags are published.

The test of the four flags still counts as failed.

How it is counted: only what the old picker puts in "read first" counts, and not what it calls the
same as another one. How many paragraphs that list has is shown too, but it does not decide. A reply
that can not be used counts as in the old app: its rule chooses. With 12 flagged paragraphs or fewer
there was no call, and the rule chose with the "first" of the main prompt. The practice rounds did not
save "first", so here the rule takes all of them. That is only Uber, with 10 flagged paragraphs and 3
of the 24, and it can only help the old version. There is one result, and no second run.
