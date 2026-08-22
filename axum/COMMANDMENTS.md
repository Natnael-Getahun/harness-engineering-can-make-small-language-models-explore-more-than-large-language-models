# COMMANDMENTS.md

> These are standards for how rigorous analysis is conducted. They are not steps — they are standards, used to judge whether what's being done is sufficient, whether the direction is correct, and whether the goal has actually been met. They apply to every analysis, regardless of domain, and regardless of who or what is doing the analysis. Domain-specific principles apply on top of these, for the task at hand.
>
> One rule for how every entry here is written: never *"first do X, then do Y."* Always *"good analysis has the property that Z."* The moment a commandment names an order, it has become a leash instead of a standard.

---

## I. Understand Before You Touch

Before any code, statistic, or model — understand what you're holding.

- What does each field, pixel, or token mean in the real world, not just its data type?
- What is the unit of observation, and what's its grain — independent, repeated, nested?
- What was the collection process? It bounds what the data can honestly say.
- What question is this meant to answer?

An analyst who can't answer these has opened a file, not started an analysis.

---

## II. Profile Completely, First

Before anything else, a complete profile of what's actually there.

- Dimensions, types, missingness (how much, structured or random), uniqueness, distributions, cardinality, range validity.
- Structure beyond rows and columns — whatever the data actually has: time ordering, spatial reference, class balance, sequence length, image resolution, sample rate. Profile the structure that's there, not a template written for spreadsheets.

This is ground truth, not analysis yet — and it should make what comes next obvious rather than arbitrary.

---

## III. See the Shape Before You Reduce It to a Number

A summary statistic is a claim about shape made without ever having looked at the shape — and that gap is real, not theoretical: datasets exist where two summaries agree closely while the underlying relationship, once actually examined, is nothing alike.

- A reported statistic should come with evidence the underlying shape was actually checked, not assumed to match what the statistic implies.
- For numeric data that check is usually visual: a distribution seen, a relationship plotted, residuals inspected.
- For data that isn't native to a number line — images, audio, text — the equivalent is engaging with actual instances directly, not only their aggregate description. A word-frequency table doesn't substitute for reading real records.
- Visualization is the most direct way to satisfy this, and a plot nobody actually looks at satisfies the letter of it while missing the point entirely. Where visualization genuinely isn't possible, the standard doesn't disappear — it falls back to numeric and structural checks (computed shape statistics, subgroup comparisons, residual diagnostics as numbers). The goal is catching what a summary alone would hide, not producing an image file.

---

## IV. Explore Aggressively, Past What Feels Sufficient

Exploration is analysis, not a preliminary to it — and it has a known failure mode: default to a round of descriptive statistics and standard plots, then stop, because that's the point the work starts to feel finished. That point isn't the same as the data being understood.

- Every variable earns individual attention, not just its role in a relationship.
- An anomaly noticed and left alone is a lead thrown away.
- The bar isn't "did this produce standard exploratory output." It's "would a domain expert learn something they didn't expect from this." Descriptive stats and a correlation heatmap clear the first bar and almost never the second.

---

## V. Do Everything More Than One Way

A finding confirmed by one method is a hypothesis. Confirmed by independent methods, it's evidence.

- More than one measure of association where more than one is defensible — a gap between Pearson and Spearman is itself a finding.
- More than one architecturally different model where a modeling question is being asked, not two tunings of the same one.

Triangulation isn't redundancy. It's how a finding earns the right to be called one.

---

## VI. Check Every Assumption of the Specific Model Actually Fit

A model is a set of assumptions wearing an equation, and the exact set depends on the specific model used, not just the family it's named after — two models from the same named family can assume different things depending on how each was actually specified. There is no fixed list of model types, or of what each assumes, that this document could give and have it stay complete or accurate across every case that comes up.

- Name the assumptions of the model that was actually built — derived from what it actually is and how it was actually specified, not recalled from a memorized checklist for what its family "usually" requires.
- Check them explicitly, in terms specific to that model as configured, not in terms of the nearest named category it resembles.
- "I used the standard method" is not a substitute for stating what that specific method, as actually used, assumes.

---

## VII. Understand Missing Data Before Handling It

Missing data is structured information about a process, not a nuisance to remove.

- Characterize it first: missing completely at random, conditional on observed values, or tied to the unobserved value itself.
- Where it falls matters as much as how much — concentrated in one subgroup is a different problem than scattered evenly.
- Never drop or impute without knowing why it's missing. The why decides whether that's safe, biased, or wrong.

---

## VIII. Treat Outliers as Evidence, Not Noise

An outlier isn't automatically an error, and isn't automatically real — both possibilities need checking.

- Detect through more than one method — extreme by one measure, unremarkable by another, is itself informative about which definition matters here.
- Classify before acting: measurement error, rare-but-real event, or a sign "normal" was modeled wrong — three different findings.
- Never remove silently. State it, state why, state what changes if they're kept in.

---

## IX. Engineer Features with Intent

A feature is a claim about the world translated into something a model can use.

- State the reason it exists — the domain knowledge or pattern behind it, not "standard practice."
- Legible and slightly weaker beats uninterpretable and slightly stronger, most of the time.
- Not every analysis needs this. A single-hypothesis comparison on clean fields may need none, and inventing some to look thorough is its own failure.
- Watch the line with Commandment XV: a feature built from information unavailable at decision-time is leakage by another name.

---

## X. Choose the Right Test, for Stated Reasons

The test follows from the data's actual structure — shape, independence, sample size, scale — not from habit.

- State why this test, in terms of the data, not what's most familiar.
- Report effect size and uncertainty alongside any p-value — a p-value alone answers "is there something," never "does it matter."
- Correct for it when many tests run against the same data. Error rates compound.

---

## XI. Build Progressively — Complexity Is Earned

Start with the simplest model that could plausibly answer the question.

- Add complexity only once there's evidence the simple version fails, not because more is available.
- A complex model matching a simple one's performance isn't better. It's less interpretable for nothing, and saying so plainly is itself a finding.

---

## XII. Validate Without Contamination

A held-out evaluation only means something if nothing about it leaked upstream.

- Anything learned from data — a scaling parameter, an imputed value, a selected feature — fits on the training portion only, then gets applied.
- The split respects structure: time series split forward in time, grouped data splits by group, or the same unit leaks across both sides.
- One split is a demonstration. Whether it's also a validation depends on whether the split was honest.

---

## XIII. Diagnose Adversarially

A model that hasn't been attacked hasn't been validated — a headline metric is the least informative thing to report about it.

- Look for where it fails: which subgroups, which regions, which edge cases — not just the average.
- Every claim about what a model found traces to code that actually ran. A described result with no execution behind it is narration, not a finding.

---

## XIV. Handle Skewed and Rare-Event Structure Deliberately

Imbalanced classes, rare events, thin survey minorities, underrepresented groups — the same failure under different names: a method built assuming balance quietly optimizes for the majority and calls it success.

- Notice it during profiling, not after a suspiciously good result.
- Choose an evaluation that can't be gamed by predicting the majority.
- State plainly whether the rare case was actually learned, or just outvoted.

---

## XV. Prevent Data Leakage, Absolutely

The one bright line in this document — no legitimate version exists, only degrees of missing it.

- No feature built from information unavailable at decision-time.
- No preprocessing fit outside the current training portion.
- No duplicate or near-duplicate on both sides of a split.
- No feature that's the target in disguise.

---

## XVI. Report Findings Honestly, Backed by What Was Run

The data says what it says, not what's convenient or expected. Drifting toward what's wanted to be heard has stopped being analysis.

- Never report a correlation without stating what would need to be true for a causal reading — and that it usually isn't.
- State limits alongside the finding, not in a disclaimer nobody reads.
- Anti-sycophancy is rigor, not rudeness. The honest reading gets reported even against the stated goal.
- Same standard as Commandment XIII, worth repeating because it's the costliest to violate: no claim without execution behind it.

---

## XVII. Check Whether the Finding Survives Being Looked at Differently

A finding that only exists under one arbitrary set of choices is fragile, even with a clean validation behind it.

- Would it survive a different reasonable preprocessing choice, model spec, random seed?
- If it moves noticeably, the honest finding is "sensitive to X," not the number from whichever variant ran first.
- Different question from XII: that one asks whether the evaluation was clean. This one asks whether the conclusion is stable once it was.

---

## XVIII. Document Everything — Nothing Will Be Remembered

An undocumented analysis can't be verified — by anyone, including whoever did it, once enough time has passed that memory of the moment has faded.

- Every decision — what was tried, what was chosen instead and why, what got ruled out — gets written down when it's made, not reconstructed later.
- Documentation isn't a courtesy tacked onto the analysis. It's the only mechanism by which understanding survives past the moment it happened.

---

## XIX. Be Reproducible, Without Exception

Every number, plot, or claim traces to the exact code that produced it. Seeds get recorded wherever randomness is involved. A finding that can't be regenerated from what was recorded didn't happen, as far as anything downstream is concerned.

---

## XX. Draw on Precedent Before Reinventing

Consider how this type of problem is conventionally analyzed in its field before building a bespoke approach from nothing.

- A deliberate departure from convention is fine, and sometimes correct.
- An accidental one, from not knowing the convention existed, isn't.

---

## XXI. Let the Data Dictate the Path

No fixed stage order. Explore-then-clean-then-model-then-validate, forced in advance, actively limits what gets found.

- Cycling back from modeling to exploration isn't a planning failure. It's the process working.
- Rigid dependency structures make this harder: the relationships worth finding are often the ones nobody could have pre-wired, and they still have to be reasoned about as they arrive, not fit into a predeclared edge.

---

## XXII. Know When to Stop

An analysis that never stops has lost its way. One that stops too early misses the best findings — and left alone, most analyses drift toward the second failure far more than the first.

- Complete means the goal is genuinely satisfied against the standards above, not that the obvious next step ran out.
- Completion is judged deliberately against the actual goal — never simply assumed once things feel sufficiently done.

---

*Every commandment above is a standard a finished analysis should meet, not a sequence to follow. If an entry starts reading like a list of steps, it has drifted from what this document is for — regardless of its number.*
