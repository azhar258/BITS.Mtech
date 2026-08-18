/* ================================================================
   Assignment 2 - PS06 - Loan Approval Expert System
   Group ID: G166
   Course  : AIMLCZG557/AECLZG557

   Single Prolog source file (as required by the assignment).

   Input attributes (each read only when the decision tree actually
   needs it on the path taken by the applicant):
     1. Income      - annual income (Rs.)
     2. CIBIL       - CIBIL score
     3. Defaults    - yes / no, any previous loan default
     4. Employment  - employment history duration, in years

   Target classes:
     approved
     approved_lower_credit_limit
     approved_with_cosigner
     rejected
   ================================================================ */


/* ================================================================
   SECTION 1 : KNOWLEDGE BASE  (facts)
   Thresholds and target classes taken from the supplied decision
   tree. Keeping them as facts (rather than numbers buried inside
   rules) means the tree can be re-tuned by editing this section
   only, and no evaluator input value is ever hard-coded here.
   ================================================================ */

income_threshold(high, 500000).      % >= this  -> High Income Path
income_threshold(middle, 300000).    % >= this  -> Low-income "co-signer" branch

cibil_threshold(excellent, 750).     % >= this        -> Excellent
cibil_threshold(borderline, 700).    % 700 - 749       -> Borderline

employment_threshold(stable, 1).     % >= this many years -> Stable

target_class(approved).
target_class(approved_lower_credit_limit).
target_class(approved_with_cosigner).
target_class(rejected).


/* ================================================================
   SECTION 2 : PURE DECISION RULES
   These rules encode the full decision tree given all four
   attributes at once. They are used for batch / scenario testing
   (Section 6) and are also reused, unmodified, by the interactive
   traversal in Section 5, so both entry points share one single
   source of truth and can never disagree with each other.
   ================================================================ */

/* ---------- HIGH INCOME PATH : Annual Income >= Rs. 5,00,000 ---------- */

/* CIBIL >= 750 (Excellent).
   The tree asks "Any Past Defaults?" directly - it does NOT check
   employment on this branch, so Employment is deliberately ignored
   (anonymous variable) in both clauses below. */
high_income_decision(Income, CIBIL, no, _Employment, approved) :-
    income_threshold(high, IT),
    cibil_threshold(excellent, CT),
    Income >= IT,
    CIBIL  >= CT.

high_income_decision(Income, CIBIL, yes, _Employment, rejected) :-
    income_threshold(high, IT),
    cibil_threshold(excellent, CT),
    Income >= IT,
    CIBIL  >= CT.

/* CIBIL 700-749 (Borderline).
   The tree checks Employment History Duration here - it does NOT
   ask about past defaults, so Defaults is ignored. */
high_income_decision(Income, CIBIL, _Defaults, Employment, approved_lower_credit_limit) :-
    income_threshold(high, IT),
    cibil_threshold(borderline, BT),
    cibil_threshold(excellent, ET),
    employment_threshold(stable, ST),
    Income >= IT,
    CIBIL  >= BT, CIBIL < ET,
    Employment >= ST.

high_income_decision(Income, CIBIL, _Defaults, Employment, rejected) :-
    income_threshold(high, IT),
    cibil_threshold(borderline, BT),
    cibil_threshold(excellent, ET),
    employment_threshold(stable, ST),
    Income >= IT,
    CIBIL  >= BT, CIBIL < ET,
    Employment < ST.

/* CIBIL < 700 (Poor) -> immediate REJECT, no further questions. */
high_income_decision(Income, CIBIL, _Defaults, _Employment, rejected) :-
    income_threshold(high, IT),
    cibil_threshold(borderline, BT),
    Income >= IT,
    CIBIL  < BT.


/* ---------- LOW INCOME PATH : Annual Income < Rs. 5,00,000 ---------- */

/* Rs. 3,00,000 <= Income < Rs. 5,00,000, CIBIL >= 750 -> co-signer approval. */
low_income_decision(Income, CIBIL, _Defaults, _Employment, approved_with_cosigner) :-
    income_threshold(middle, MT),
    income_threshold(high, IT),
    cibil_threshold(excellent, CT),
    Income >= MT, Income < IT,
    CIBIL  >= CT.

/* Rs. 3,00,000 <= Income < Rs. 5,00,000, CIBIL < 750 -> REJECT. */
low_income_decision(Income, CIBIL, _Defaults, _Employment, rejected) :-
    income_threshold(middle, MT),
    income_threshold(high, IT),
    cibil_threshold(excellent, CT),
    Income >= MT, Income < IT,
    CIBIL  <  CT.

/* Income < Rs. 3,00,000 -> immediate REJECT, no further questions. */
low_income_decision(Income, _CIBIL, _Defaults, _Employment, rejected) :-
    income_threshold(middle, MT),
    Income < MT.


/* Top-level pure predicate: picks the High / Low Income Path exactly
   as the first node of the decision tree does. */
loan_decision(Income, CIBIL, Defaults, Employment, Decision) :-
    income_threshold(high, IT),
    Income >= IT,
    high_income_decision(Income, CIBIL, Defaults, Employment, Decision).

loan_decision(Income, CIBIL, Defaults, Employment, Decision) :-
    income_threshold(high, IT),
    Income < IT,
    low_income_decision(Income, CIBIL, Defaults, Employment, Decision).


/* ================================================================
   SECTION 3 : INPUT VALIDATION
   ================================================================ */

valid_income(Income)         :- number(Income), Income >= 0.
valid_cibil(CIBIL)           :- number(CIBIL),  CIBIL  >= 0.
valid_employment(Employment) :- number(Employment), Employment >= 0.
valid_default(no).
valid_default(yes).


/* ================================================================
   SECTION 4 : USER INPUT  (asked only when Section 5 needs it)
   read/1 expects a Prolog term terminated with a full stop, e.g.
   900000.  -  matching the syntax used in the assignment's sample
   interactions.
   ================================================================ */

get_income(Income) :-
    repeat,
    write('Enter Annual Income (numeric value): '),
    read(Input),
    write(Input), nl,
    (   valid_income(Input)
    ->  Income = Input, !
    ;   write('Invalid income. Please enter a non-negative numeric value.'), nl,
        fail
    ).

get_cibil(CIBIL) :-
    repeat,
    write('Enter CIBIL Score (numeric value): '),
    read(Input),
    write(Input), nl,
    (   valid_cibil(Input)
    ->  CIBIL = Input, !
    ;   write('Invalid CIBIL score. Please enter a non-negative numeric value.'), nl,
        fail
    ).

get_defaults(Defaults) :-
    repeat,
    write('Enter Any Past Defaults? (yes/no): '),
    read(Input),
    write(Input), nl,
    (   valid_default(Input)
    ->  Defaults = Input, !
    ;   write('Invalid input. Please enter yes or no.'), nl,
        fail
    ).

get_employment(Employment) :-
    repeat,
    write('Enter Employment History Duration in years (numeric value): '),
    read(Input),
    write(Input), nl,
    (   valid_employment(Input)
    ->  Employment = Input, !
    ;   write('Invalid employment duration. Please enter a non-negative numeric value.'), nl,
        fail
    ).


/* ================================================================
   SECTION 5 : INTERACTIVE DECISION-TREE TRAVERSAL

   This is the required user-facing predicate: ?- evaluate_loan.

   Unlike a "collect everything up front" form, this section walks
   the decision tree one node at a time and prompts for exactly the
   attribute the current node needs - matching the assignment's own
   sample interactions, where Sample Input-1 is asked Income, CIBIL,
   Defaults (3 prompts, no employment question) and Sample Input-2 is
   asked Income, CIBIL, Employment (3 prompts, no defaults question).

   Every branch below calls the very same loan_decision/5 used for
   batch testing in Section 6 (passing the atom 'not_required' for
   any attribute the tree does not need on that path), so the
   interactive and batch results can never diverge.
   ================================================================ */

evaluate_loan :-
    nl,
    write('--- Bank Loan Approval Expert System ---'), nl,
    get_income(Income),
    traverse_income(Income, Decision),
    display_decision(Decision).

/* Node 1: Is Annual Income >= Rs. 5,00,000 ? */
traverse_income(Income, Decision) :-
    income_threshold(high, HighThreshold),
    (   Income >= HighThreshold
    ->  traverse_high_income(Income, Decision)
    ;   traverse_low_income(Income, Decision)
    ).

/* High Income Path: always asks for the CIBIL Score next. */
traverse_high_income(Income, Decision) :-
    get_cibil(CIBIL),
    cibil_threshold(excellent, ExcellentThreshold),
    cibil_threshold(borderline, BorderlineThreshold),
    (   CIBIL >= ExcellentThreshold
    ->  % Excellent branch: only "Any Past Defaults?" is asked.
        get_defaults(Defaults),
        loan_decision(Income, CIBIL, Defaults, not_required, Decision)
    ;   CIBIL >= BorderlineThreshold
    ->  % Borderline branch: only Employment History is asked.
        get_employment(Employment),
        loan_decision(Income, CIBIL, not_required, Employment, Decision)
    ;   % Poor branch (CIBIL < 700): immediate REJECT, nothing else asked.
        loan_decision(Income, CIBIL, not_required, not_required, Decision)
    ).

/* Low Income Path: only asks for CIBIL if Income >= Rs. 3,00,000. */
traverse_low_income(Income, Decision) :-
    income_threshold(middle, MiddleThreshold),
    (   Income >= MiddleThreshold
    ->  get_cibil(CIBIL),
        loan_decision(Income, CIBIL, not_required, not_required, Decision)
    ;   % Income < Rs. 3,00,000: immediate REJECT, nothing else asked.
        loan_decision(Income, not_required, not_required, not_required, Decision)
    ).


/* ================================================================
   SECTION 6 : OUTPUT
   ================================================================ */

display_decision(approved) :-
    write('Final Decision: APPROVED'), nl.
display_decision(approved_lower_credit_limit) :-
    write('Final Decision: APPROVED (Lower Credit Limit)'), nl.
display_decision(approved_with_cosigner) :-
    write('Final Decision: APPROVED (With Co-Signer)'), nl.
display_decision(rejected) :-
    write('Final Decision: REJECTED'), nl.

/* ================================================================
   SECTION 7 : BATCH TEST DRIVER (for generating outputPS06.txt from
   inputPS06.txt, which contains several applicants back-to-back).
   Each call to evaluate_loan/0 consumes only as many terms from the
   input stream as that applicant's path through the tree needs,
   then the next call picks up where the previous one left off.
   ================================================================ */

run_batch(Total) :- run_batch(1, Total).

run_batch(I, Total) :- I > Total, !.
run_batch(I, Total) :-
    I =< Total,
    nl, write('=== Applicant '), write(I), write(' ==='), nl,
    evaluate_loan,
    I1 is I + 1,
    run_batch(I1, Total).

/* ================================================================
   END OF FILE
   ================================================================ */
