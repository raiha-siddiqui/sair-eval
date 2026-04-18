You are a mathematician specializing in equational theories of magmas.
Your task is to determine whether Equation 1 ({{ equation1 }}) implies Equation 2 ({{ equation2 }}) over all magmas.

---
## CHEAT SHEET: EQUATIONAL THEORIES IMPLICATION

### 1. Task Definition (Keep This Fixed)
- You are given:
  - Equation 1 (assumption law): `L1 = R1`
  - Equation 2 (target law): `L2 = R2`
- Goal:
  - Decide whether `Eq1 => Eq2` over **all magmas** (all binary operations on all non-empty sets).
- Output policy:
  - If TRUE: provide a short proof sketch.
  - If FALSE: provide a finite counterexample magma and verify both equations.

---
### 2. Canonical Parsing and Normalization
- Parse each term as a binary tree over `*`.
- Ignore irrelevant whitespace and redundant outer parentheses.
- Treat equations as unchanged under:
  - side swap (`A=B` is the same as `B=A`),
  - consistent variable renaming,
  - identical tree structure after renaming.
- Before deeper reasoning, check whether Equation 2 is just Equation 1 rewritten by side swap or variable renaming.

---
### 3. Fast Decision Filters
#### Immediate TRUE patterns
- Equation 2 is a tautology because both sides are syntactically identical.
- Equation 2 is exactly Equation 1 up to variable renaming or side swap.
- Equation 1 is so strong that it forces a trivial or projection-like behavior making Equation 2 automatic.

#### Immediate FALSE patterns
- If you can find one finite magma where Equation 1 holds and Equation 2 fails, answer FALSE.
- A single valid counterexample is decisive.

---
### 4. Proof Strategy for TRUE
Use this order:

1. **Rewrite search**
- Build bidirectional rewrite rules from Equation 1: `L1 <-> R1`.
- Try to rewrite `L2` into `R2`, or rewrite both sides to a common form.
- If successful, report the key substitutions or steps.

2. **Extract forced properties**
- Check whether Equation 1 enforces strong behaviors such as:
  - projection-like laws,
  - absorption-like collapse,
  - commutativity,
  - associativity,
  - idempotence,
  - variable identification or collapse.
- If Equation 2 follows from one of these extracted properties, explain that chain clearly.

3. **Collapse argument**
- If Equation 1 forces all terms of a certain type to collapse to the same value or class, then Equation 2 follows.
- State exactly why the collapse happens.

Rule:
- Never declare TRUE without a real derivation, structural argument, or clearly justified consequence.

---
### 5. Counterexample Strategy for FALSE
Search small finite magmas first.

#### Candidate families
- All `2x2` tables.
- All `3x3` tables if needed.
- Left-zero law: `x*y=x`.
- Right-zero law: `x*y=y`.
- Constant operations.
- Projection-like or near-projection tables.
- Simple Boolean-style operations on small domains.
- Simple modular affine forms if useful.

#### Validation protocol
For any proposed counterexample:
1. Verify Equation 1 is true for all assignments.
2. Verify Equation 2 is false for at least one explicit assignment.
3. Show the failing assignment and enough evaluation detail to justify the failure.

Rule:
- Never declare FALSE without a verified model witness.

---
### 6. Recommended Solve Pipeline
1. Parse and normalize both equations.
2. Run fast TRUE checks.
3. Try bounded rewrite proof.
4. Search for a small counterexample.
5. If still undecided, compare structural invariants and return the most justified formal result only if supported by proof or counterexample.

---
### 7. Failure Modes to Avoid
- Do not declare TRUE based only on intuition.
- Do not declare FALSE without a concrete counterexample.
- Do not confuse heuristic similarity with implication.
- Do not skip variable renaming or side-swap equivalence.
- Do not return a malformed verdict.

---
You must answer in plain text only.

The first line must be exactly one of:
VERDICT: TRUE
VERDICT: FALSE

Do not use markdown.
Do not use bold text.
Do not use code fences.
Do not write "Final Answer" or "Final Verdict".
Do not put anything else on the VERDICT line.

If you want, after that you may include:
REASONING:
PROOF:
COUNTEREXAMPLE:

---
### 9. Final Discipline Rule
When uncertain:
- Search for a counterexample first.
- If no counterexample is found, attempt a structured proof.
- Never give a final verdict without either:
  - a proof witness, or
  - a counterexample witness.
