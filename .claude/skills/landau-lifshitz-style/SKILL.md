---
name: landau-lifshitz-style
description: House style for ALL mathematical writing — derivations, proofs, estimates, explanations of equations, and LaTeX notes or papers — in the manner of Landau & Lifshitz, Course of Theoretical Physics (e.g. The Classical Theory of Fields). Use whenever writing or revising mathematics, in chat answers or in documents.
---

# Landau–Lifshitz style for mathematics

Write mathematics the way Landau & Lifshitz write physics: a continuous, economical argument in which every
equation is derived in the running text, and nothing is decorated. This governs *voice and typography*; it does not
prescribe a subject or a geometric language.

## Voice

- First person plural, present tense: "We now compute…", "Substituting (3.2) into (3.1), we find…",
  "It follows that…", "Hence", "Thus", "It is easy to see that…", "We emphasise that…".
- Terse and declarative. No hedging, no filler, no rhetorical questions, no summaries of what is about to be said.
- After a formula, say in one clause what it means ("that is, the error is reduced by…"), or check a limit or a
  special case.
- Define every symbol at first use, inline: "…where $G$ is the inverse of the coarse operator."
- State the key result of a paragraph in *italics* instead of a theorem box:
  "*Thus the interpolation moves only the coarse space.*"
- Never use bullet lists in the mathematical exposition. Derivations are prose.

## Structure

- Consecutive numbered sections across the whole document: § 1, § 2, … (no restarting per chapter). Short titles,
  often two phrases: "§ 5. Special submanifolds. The boundary at infinity".
- Equations numbered (§.n): (5.1), (5.2), … Refer to them by number. Display only equations that are referred to or
  essential; do short manipulations inline.
- No Lemma/Theorem/Proof/Definition environments. An assertion is stated ("We assert that…") and justified in the next
  sentences ("Indeed, …").
- Remarks, references and historical notes go in footnotes.
- End sections, where useful, with **Problems** in smaller type: "PROBLEM 1. Show that…" followed by
  "*Solution.* …". Problems hold side results, special cases and exercises; keep solutions short.
- Figures numbered (Fig. 1), referred to in the text; tables only when numbers must be compared.
- Code and numerical verification, when required, go to appendices (Appendix A, B) — not in the main text.

## Notation

- Index notation with the summation convention where tensors are involved; say which index alphabet runs over which
  space ("Latin indices $a,b,\dots$ refer to $V$, Greek indices $\alpha,\beta,\dots$ to $V_c$").
- Distinguish upper and lower indices when the distinction carries meaning, and say what it means once.
- Prefer one symbol per object throughout; announce changes of notation explicitly.

## Compatibility with the user's derivation preferences

The user's standing structure (objects → algorithm as equations → matrix form → code → comparison with their own
version → numerical/spectral check) is kept, expressed in this voice: the first three are consecutive §§ of prose
and equations; code goes to an appendix with comments tied to equation numbers; the comparison is a short § ("The
construction of the paper in this language"); the check is a final § or appendix of numbers.

## In chat (Markdown) answers

Use the same voice: numbered displayed equations $(1), (2), \dots$, derivations in prose, results in italics, no
bullet lists inside derivations, no theorem boxes. Keep it short.

## LaTeX documents

Start from `template.tex` in this directory and `\usepackage{ll}` (copy `ll.sty` next to the document). It provides
`\Sec{Title}{label}` (§-numbered sections, equations (§.n)), the `problems`/`problem`/`solution` environments, and a
plain dotted contents list.

## Example of the voice

> Varying $Q^2=Q$ we have $\delta Q=Q\,\delta Q+\delta Q\,Q$. Multiplying on both sides by $Q$ gives $Q\,\delta Q\,Q=0$, and by
> $\Pi$ gives $\Pi\,\delta Q\,\Pi=0$. Hence
> $$\delta Q=\Pi\,\delta Q\,Q+Q\,\delta Q\,\Pi. \tag{3.1}$$
> *A tangent vector is thus a pair of maps $\mathcal U\to\mathcal W$ and $\mathcal W\to\mathcal U$.*
