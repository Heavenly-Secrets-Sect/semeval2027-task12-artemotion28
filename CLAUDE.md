# semeval2027-task12-artemotion28

System for SemEval-2027 Task 12: ArtEmotion-28 (https://github.com/artemotion-28/artemotion-28). Part of the shared-task portfolio; see the `shared-task-workflow` skill.

## Commands
- Test: `python -m pytest -q`
- Run on Kaggle: publish a release; see `kaggle-run.yml` (round dispatched by the message-talisman bot). Pre-release = dry run.
- Download result zips into `runs_inbox/`: see KB note `70_Van-hanh/kaggle-tai-ket-qua.md`.

## Hard rules
- Never commit `.env`, tokens, webhook URLs, result zips, or task data (repo is public; data licenses may forbid it).
- Do not create a release, launch a Kaggle session, or submit to the task platform without asking.
- Do not change metrics or criteria after a run: record it in `DEVIATIONS.md` with reason and date.
- Do not put this repo's URL or author names in a double-blind submission before camera-ready.

## Conventions
- One experiment = one file in `configs/`, named `<id>_<description>`.
- Report numbers with seeds and baseline; record the git sha in each result.

## Links
- Project registry: ~/Desktop/Workspace/PROJECTS.md
