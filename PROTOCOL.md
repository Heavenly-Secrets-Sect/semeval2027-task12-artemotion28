# PROTOCOL: semeval2027-task12-artemotion28
Version: v1 (set at Khởi động; bump to v2 at Chốt). Frozen: YYYY-MM-DD, commit <sha>.

## Frozen evaluation protocol (changes go in the log below, never silently)
- Primary metric and tie-break:
- Selection data and grouping (group by target / document / painting / scenario, never by row):
- Dev use: repeated grouped CV on train+dev for selection; the official dev is a second check only (yes/no):
- Seeds: exploration 3; candidates 5 (42, 123, 2024, 7, 99). Same seeds for every compared arm.
- Selection rule: adopt a change only if the mean gain exceeds 1 SD of the reference AND the paired CI excludes 0, on grouped CV and on official dev, same direction.
- Variant budget before Chốt: 8 (count every variant tried, failures included).
- Confirmatory hypotheses (at most 3):
- Final-submission rule (which system, chosen how, fixed before any test score is seen):
- Official submission limits for this task:
- Exploratory work is labelled exploratory and gets no p-values. Never use a leaderboard as a dev set.

## Change log (append only)
| Date | What changed | Why | Had results been seen? | Effect on conclusions |
|---|---|---|---|---|
