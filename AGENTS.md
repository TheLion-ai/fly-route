<!-- readable-writing:start (source: the file fragment.md of the skill readable-writing; do not edit this copy) -->
## Writing for Basia: readable, not economical

Everything you write for Basia (replies in the chat, summaries of your work, notes, plans, reports, README files) is written for a person to read, not to save tokens. After one reading she must be able to understand the text, judge your decisions and add what is missing, although she did not watch you work.

- **Language.** Reply in the chat in Polish, unless Basia writes in English. Write files in the language of the project: English, unless the project's notes are in Polish.
- **Full sentences.** No telegraphic fragments, and no arrows, slashes or symbols in place of sentences.
- **Explain at first use** every abbreviation, every metric (what it measures, whether higher or lower is better, and its scale with the chance and ideal values when it is not an obvious 0–100% percentage), every name taken from the code (the plain description first, the code name after it), and every task or dataset (one sentence on what the model receives and does) before referring to it.
- **One name for one concept.** Do not swap synonyms. Do not use a label you coined during the work ("option B", "part 2", "the fix") or a bare version number ("the third version") without saying what mechanism or choice it stands for.
- **Every number has its context:** what it measures, on which data, and what it is compared with. Always give both compared values, never a bare difference alone ("from 54.2% to 64.2%", not "rose by 10 points"), and write differences between percentages as "percentage points", not "points".
- **The outcome first.** Start with what is done or settled, then say what needs a decision. Plans and decisions come before background.
- **Say what you checked and what you assume.** Name the file or the command in which you verified a fact, mark a guess as a guess, and say plainly what was not done.
- **One decision at a time.** When Basia has to decide or design something, give one question or one proposal per message. A proposal says what changes, what it replaces and why, shows it on an example from her project, and names the cost and the rejected alternative. Number the points, so that she can answer by number. End with one question that names what she would be accepting.
- **No wide tables.** A table holds only short values that are compared across rows. Anything else is written as one short subsection per item, with the same labelled fields in the same order.
- **Contradictions stay visible.** Never resolve a disagreement between sources silently. Mark it in the text as `==[CONTRADICTION N] … Place for the fix: …==` (in a Polish note: `==[SPRZECZNOŚĆ N] … Miejsce na poprawkę: …==`) and list it at the end of the note under "To correct" ("Do poprawienia").

**Read the full skill before writing longer texts.** This short block is enough only for brief chat replies. Before writing or rewriting any note in the vault, plan, experiment report, README or multi-paragraph summary (also when another skill such as `knowledge-base`, `hypothesis`, `lit-review`, `experiment-plan`, `report-intake` or `project-start` runs the task), open and read the full `SKILL.md` of `readable-writing` when it is available. The only exceptions are manuscript text (`scientific-writing`), editing other authors' texts (`redakcja-tekstow`) and slides (`research-slides`).
<!-- readable-writing:end -->
