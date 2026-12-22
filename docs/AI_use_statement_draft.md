# AI-use statement (draft, one page) — Group 13

*Draft for the group to edit. The course requires a one-page statement plus links to the AI chats used. Every number in the report has been re-run from the notebooks and checked by the group.*

**Tool used.** Claude (Anthropic), used inside a Claude project with access to our data folder.

**What we used it for**
1. *Scoping.* Turning the professor's feedback into one broad objective and five sub-questions, choosing the four regimes, and drafting the project brief.
2. *Code.* Writing and debugging the Python that builds the firm-year panel from CMIE Prowess (`build_panel_v3.py`, `build_monthly.py`) and the two analysis notebooks (logit models, DeLong tests, break tests, backtest, factor regressions).
3. *Checking our own work.* A critical review of the first versions found five problems that we then fixed: a reporting break in working capital at FY2011, a leak in the lead-time table, a units mistake in reading one coefficient, over-strong claims in the backtest, and a distress label that needed an outside check (IBBI). The change log (`CHANGELOG.md`) records each fix and its effect.
4. *Drafting.* First drafts of the interpretation text and slide wording, which we rewrote.
5. *Slides.* Laying out the deck in PowerPoint and Canva. The cover picture (radar with towers) was made with Canva's AI image generator. It is decoration and shows no data.

**What we did ourselves**
- Chose the topic and the user (an equity investor / fund risk desk) and decided the scope.
- Downloaded all data from CMIE Prowess, IBBI and RBI, and hand-collected the 57 manipulation cases from SEBI orders and news (with evidence grades).
- Decided every modelling choice after discussing the options (labels, regimes, sample, robustness checks).
- Re-ran both notebooks top to bottom and checked every number on the slides and in the report against the output tables.

**Limits we kept in mind**
- AI output can be wrong. One early AI-built target leaked information (an AUC of 0.90 that fell to 0.63 once fixed), which is why every result was re-checked against the data.
- The AI did not have access to anything beyond the data we gave it. Facts about Indian regulation (IBC, Ind AS, Revised Schedule VI, SEBI LODR) were checked against the original sources cited in the report.

**Links to the AI chats** *(add each member's chats)*
- Project thread: scoping, data and Notebooks 1–2 — https://claude.ai/code/project/chan_01Lgyt8XoN2xpz4Cw9n5jjbP?thread=cmsg_01Lgyt8XoN2xpz4Cw9n5jjbPL6c8otNfsUHdhkhJLJCUYE
- Project thread: critical review and fixes — https://claude.ai/code/project/chan_01Lgyt8XoN2xpz4Cw9n5jjbP?thread=cmsg_01Lgyt8XoN2xpz4Cw9n5jjbPJBznS4R4yHsesxwjBdFeKK
- *(other members' chats)*

*Note: these project links may need to be shared or exported before the professor can open them. Check this before submitting.*
