# Physical AI Knowledge DB

NYU Introduction to AI · Team `js15595` · Submissions 1 and 2

This project answers questions about vision-language-action models using structured records and evidence from 31 papers. The command-line agent connects experimental results, training datasets and figure observations to specific PDF pages. When the library does not support an answer, the agent can report insufficient evidence.

## Submission materials

| Item | Location |
| --- | --- |
| Agent and tests | [Python package](starter/kdbagent/) · [Tests](starter/tests/) |
| Knowledge base | [Index](starter/kdb/index.md) · [Ontology](starter/kdb/ontology/) · [Action log](starter/kdb/log.md) |
| Documents | [Original PDFs](starter/kdb/papers/) · [Annotated copies](starter/kdb/annotated/) |
| Submission 1 lake | [Google Drive – Submission 1](https://drive.google.com/drive/folders/1EZG36zJk91QvZU7z9LKmmOhMfWQxwIG5?usp=sharing) · Sign in with your NYU account and open `js15595-791`. |
| Submission 2 lake | [Google Drive - Submission 2](https://drive.google.com/drive/folders/1jleYU5Ns1nclYacxvKHoI3e32GJwgyX1?usp=sharing) · Open `js15595-802`. |
| Findings | [Incremental ingestion report](Findings.pdf) |
| Uncut demo video | [Google Drive - Demo Video](https://drive.google.com/drive/folders/1J9Yaniic5UoJss9F3IvTSYHy52YftXzg?usp=sharing) · 8 min 26 s |

The [course guide](COURSE.md) describes the project framework. Use the instructions below to inspect this submission. The setup instructions in the starter guide are for an empty project.

## Submission 2

A single ingestion of [paper 2510.13626](starter/kdb/papers/2510.13626.pdf) increased the collection from 30 to 31 papers. Snapshot **802** passed local restore, validation and grounding with zero reported errors or warnings. The [findings report](Findings.pdf) details two false contradiction flags for NORA and the table entries deferred because their headers could not be verified.

The demo runs on a separate restored copy. It shows a cross-paper answer with highlighted sources, a saved analysis and a refusal when the evidence is insufficient. Saving the analysis changes only the demo copy.

## Submission 1 scope

Submission 1 uses snapshot **791**. The local export passed hash verification during restore. Both `okf-validate` and `okf-ground` reported zero errors and zero warnings on the restored lake with the LF checkout. The repository includes the seeded PDF pair for the held-out paper (`2510.13626`), so each PDF directory contains 31 files. At this checkpoint, 30 papers had been ingested. For the matching checkout, use commit `3f66841`.

| Records | Count |
| --- | ---: |
| Papers | 30 |
| Models | 139 |
| Datasets | 6 |
| Training relationships | 28 |
| Experimental results | 2,430 |
| Figure observations | 57 |
| Measurements | 14 |
| Statistical tests | 10 |
| Saved analyses | 1 |

Figure observations are counted separately from experimental results. The collection includes reviewed corrections and supplemental records. These counts describe the assembled snapshot and may differ from a fresh automated ingestion.

## Restore and verify

Use Git, Python 3.11 or newer and uv. Start in the repository root. Run the following PowerShell commands in the same session. The agent has its own locked environment under `starter`. The first sync needs access to the dependency repositories.

```powershell
Set-Location starter
uv sync --locked
uv run pytest -q
```

Download the complete export folder containing `manifest.json`. Replace the example source path with the local path to that folder. Choose a new, empty restore destination outside the checkout. The restore tool verifies the file hashes.

```powershell
$export = "G:\Shared drives\Course\js15595-802"
$restore = Join-Path $env:TEMP ("js15595-" + [guid]::NewGuid())
uv run okf-restore "$export" "$restore"
if ($LASTEXITCODE -ne 0) { throw "Restore failed" }
$cfg = Join-Path $restore "kdb.toml"
uv run okf-validate ./kdb --lake-config "$cfg"
uv run okf-ground ./kdb --lake-config "$cfg"
```

Verify both reports before making changes. Keep the generated `[lake]` section and its relative paths in place. Do not initialize or seed the restored lake.

## Ask questions

For model access, copy the appropriate top-level settings from [kdb.toml.example](starter/kdb.toml.example) **above** `[lake]` in the restored configuration. Use a local OpenAI-compatible server or an allowed OpenRouter model. Set a credit limit for a paid OpenRouter key. Keep credentials in environment variables. Never commit keys or send paper content to other hosted APIs.

```powershell
$q = "According to Table 12 of the OpenVLA paper, what is the success rate of OpenVLA on LIBERO-Long? Cite the page."
uv run kdb --config "$cfg" --kdb ./kdb ask --show "$q"
```

The expected value is **53.7%** in OpenVLA (`2406.09246`), Table 12, page 37. Check the highlighted cell and the paper ID. Another paper can report the same value. Set `$env:KDB_FULL_SOURCES = "1"` for expanded references.

Try a comparison that requires two papers and a question outside the collection.

```powershell
uv run kdb --config "$cfg" --kdb ./kdb ask "How do the Octo and OpenVLA papers describe their use of Open X-Embodiment? Cite each paper separately."
uv run kdb --config "$cfg" --kdb ./kdb ask "What is the success rate of OpenVLA on robotic mining tasks on Mars?"
```

Check that the comparison cites both original papers and the Mars question receives no invented result.

### Save an answer and inspect its evidence

Use a disposable restored lake and a separate checkout for this demonstration. The save operation writes an Analysis row and changes the snapshot. Local question history is separate from saved analysis records.

```powershell
uv run kdb --config "$cfg" --kdb ./kdb ask --show --save "$q"
uv run okf-validate ./kdb --lake-config "$cfg"
uv run okf-ground ./kdb --lake-config "$cfg"
uv run kdb --config "$cfg" --kdb ./kdb history
```

## Export procedure for the maintainer

From the configured working project, verify the intended repository revision and active lake before running the export. The integrated checkout alone does not contain the live lake.

```powershell
uv run kdb export "<local path to the shared Google Drive folder>"
```

The export contains only the latest snapshot. Record the exact Git revision and exported folder name together. Restore the synced copy into an empty directory and run both checks against the matching checkout. Preserve the first export before ingesting the held-out paper. For Submission 2, record changed rows and pages, superseded or conflicting claims with both sources, and contested rows in the findings report.

## Development notes

The agent uses Pydantic AI. Development included AI-assisted coding and preparation of review and backfill scripts. Automated validation checks structure and grounding. Assessing whether each cited passage supports the interpretation still requires reading the evidence.
