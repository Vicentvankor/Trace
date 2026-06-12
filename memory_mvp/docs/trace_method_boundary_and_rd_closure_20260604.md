# TRACE Method Boundary and RD Optimizer Closure

This note records the ICDE-facing closure for two methodological risks:
handcrafted implementation leakage and rate--distortion framing without an
auditable optimizer.

## W1: Method Contribution vs. Audited Physical Plan

The paper separates TRACE into two levels.

- Logical operator: a contract-bearing evidence-view interface
  `E_z=(z,S_z,A_z,R_z,N_z)` plus a budgeted construction objective over the
  rendered evidence code.
- Physical plan: the deployed no-label contract policy, lexical predicates,
  canonicalizers, codeword inventory, typed temporal readout, assistant-span
  readout, and prompt surfaces used in the reported row.

The paper does not claim that the exact guard order or deterministic feature
set is the universal method.  It claims that conversational-memory systems
should materialize reader-facing evidence views under a rate budget, and then
evaluates one audited physical plan for that operator.

Current supporting evidence:

- Formal interface and contract definitions are in `paper/main.tex`, Section
  2: compiled evidence view, evidence contract, data model, operator
  semantics, and Algorithm 1.
- Table I defines memory-operation contracts, not LongMemEval reporting
  labels.
- The main benchmark paragraph states that LongMemEval labels are reporting
  dimensions and are never passed to the deployed TRACE policy.
- Contract-policy separation diagnostics keep the contract language fixed and
  swap the policy to learned / LLM selectors; they underperform the audited
  physical plan but remain well above raw retrieval, showing that the
  interface is separable from one guard list.
- Same-selection controls show that the transmitted evidence code matters even
  when selected IDs are fixed.
- External selected-ID controls show that TRACE rendering can sit above
  Mem0/MAGMA-style selected memory packets, but does not replace the need for
  compatible selection.
- Typed-operator controls apply the same temporal operator to selected
  evidence from other backends; the operator is therefore a separable executable
  readout, not hidden evidence-code credit.
- Protocol hygiene states the non-claim explicitly: the exact guard order,
  lexical predicate set, and typed-readout inventory are one audited physical
  plan, analogous to one query plan for a logical operator.

## W2: Rate--Distortion Layer as an Auditable Optimizer

The deployed system does not solve the exact expected-distortion objective.
Instead, it instantiates a physical cost model with normalized components:
contract compatibility, query-aligned information gain, slot coverage,
decoder-support gain, redundancy risk, stale/conflict risk, and rendered
evidence-code rate.

The optimizer constants are documented and exposed:

- `(\lambda_b,\lambda_i,\lambda_c)=(1.15,0.75,1.05)`
- decoder-support gain has unit weight
- `(\lambda_r,\lambda_s)=(0.45,0.85)`
- rate exponent `eta=0.35`
- utility cutoff after support floor `0.015`
- support floors: state 3, constraint 2, prior-act 2, aggregation 5,
  temporal 3

The constants are described in the paper as unit-scale physical-cost priors
after component normalization, not as fitted semantic-judge parameters.

Current supporting evidence:

- Algorithm 1 uses the marginal score
  `DeltaD_hat(m|S)/(rho(m|S)+epsilon)^eta` under a rendered-rate constraint.
- The deployed algorithm spec records RD constants and no-label inference flags.
- The RD sensitivity diagnostic perturbs one physical constant at a time on
  S500, M500, and O500 with no reader or judge calls.
- The diagnostic shows that rate exponent, utility cutoff, candidate-pool cap,
  and moderate coverage changes are stable, while the sensitive knobs are
  interpretable: support floors protect multi-row completeness and aggressive
  risk penalties can hide useful competing evidence.

This closes the intended ICDE claim: TRACE contributes a logical
evidence-view operator and an auditable physical optimizer interface, while the
reported deterministic plan is one transparent instantiation rather than a
claim that the exact heuristic inventory is uniquely optimal.
