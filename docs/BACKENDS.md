# lost-in-transcription — outside backends

Tiered backlog of every outside source or service this project talks to (rule: every project with outside sources keeps this file).
Status: live · planned · idea. Account/plan: what it needs. Caveats: rights/terms. Token: the credential the call needs (name the vault item or the kind, never a value). Token-less by: a route that needs no credential, or "unclear".

| tier | backend | what for | account / plan | caveats | status | Token | Token-less by |
|---|---|---|---|---|---|---|---|
| vendor | Mozilla Data Collective and DrivenData, the Lost in Transcription competition | the competition data layout and the submission | competition registration unclear | the competition requires MPL-2.0 for winning solutions (README.md:36-37) | live (submission) | unclear | unclear |
| feed | Hugging Face dataset google/fleurs (FLEURS es_419 transcripts) | source of src/es_words.txt, a 9,878-word list derived from it | none named in repo | CC BY 4.0 (README.md:41) | live (derived list in repo) | none named in repo | unclear (whether anything is fetched at run time is not stated) |
| vendor | Whisper large-v3 (faster-whisper) and Omnilingual ASR 3B model weights, kept in models/ and not in git | the two ASR models the code loads | model sources not named in repo | licenses: Whisper MIT, Omnilingual ASR Apache-2.0 (README.md:36-37) | live | unclear | unclear |

## Where this came from

- Competition and submission: README.md:3-4.
- Omnilingual ASR default and models/ not in git: README.md:9, README.md:11.
- Whisper model directory: README.md:20; the model load in code: src/omni.py:59.
- FLEURS source and CC BY 4.0: README.md:40-41.
- External model licences: README.md:36-37.

Skeleton written 2026-12-10 from the repo's own files only; unclear cells are for the owner.
