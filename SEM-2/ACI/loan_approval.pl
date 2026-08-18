
/* ================================================================
   Assignment 2 - PS06 - Loan Approval Expert System
   Group ID: G166

   Single Prolog source file required by the assignment.

   Input attributes:
     1. Income       - annual income
     2. CIBIL        - CIBIL score
     3. Defaults     - yes/no previous loan defaults
     4. Employment   - employment history duration in years

   Target classes:
     approved
     approved_lower_credit_limit
     approved_with_cosigner
     rejected
   ================================================================ */


/* ================================================================
   KNOWLEDGE-BASE FACTS
   These facts store the decision-tree thresholds and target classes.
   ================================================================ */

income_threshold(high, 500000).
income_threshold(middle, 300000).

cibil_threshold(excellent, 750).
cibil_threshold(borderline, 700).

employment_threshold(stable, 1).

target_class(approved).
target_class(approved_lower_credit_limit).
target_class(approved_with_cosigner).
target_class(rejected).


/* ================================================================
   HIGH-INCOME PATH
   Annual Income >= Rs. 5,00,000
   ================================================================ */

/*
   CIBIL >= 750:
   - No previous default  -> APPROVED
   - Previous default     -> REJECTED

   IMPORTANT:
   The supplied decision tree does NOT check employment after a
   previous default in this branch. Therefore Employment is ignored
   using the anonymous variable _Employment.
*/
high_income_decision(Income, CIBIL, no, _Employment, approved) :-
    income_threshold(high, IncomeThreshold),
    cibil_threshold(excellent, CibilThreshold),
    Income >= IncomeThreshold,
    CIBIL >= CibilThreshold.

high_income_decision(Income, CIBIL, yes, _Employment, rejected) :-
    income_threshold(high, IncomeThreshold),
    cibil_threshold(excellent, CibilThreshold),
    Income >= IncomeThreshold,
    CIBIL >= CibilThreshold.


/*
   CIBIL 700 to below 750:
   - Employment >= 1 year -> APPROVED (Lower Credit Limit)
   - Employment < 1 year  -> REJECTED

   Previous-default status is not used in this branch because the
   decision tree does not ask for it here.
*/
high_income_decision(
    Income, CIBIL, _Defaults, Employment, approved_lower_credit_limit
) :-
    income_threshold(high, IncomeThreshold),
    cibil_threshold(borderline, BorderlineThreshold),
    cibil_threshold(excellent, ExcellentThreshold),
    employment_threshold(stable, StableYears),
    Income >= IncomeThreshold,
    CIBIL >= BorderlineThreshold,
    CIBIL < ExcellentThreshold,
    Employment >= StableYears.

high_income_decision(
    Income, CIBIL, _Defaults, Employment, rejected
) :-
    income_threshold(high, IncomeThreshold),
    cibil_threshold(borderline, BorderlineThreshold),
    cibil_threshold(excellent, ExcellentThreshold),
    employment_threshold(stable, StableYears),
    Income >= IncomeThreshold,
    CIBIL >= BorderlineThreshold,
    CIBIL < ExcellentThreshold,
    Employment < StableYears.


/* CIBIL < 700 -> REJECTED. */
high_income_decision(
    Income, CIBIL, _Defaults, _Employment, rejected
) :-
    income_threshold(high, IncomeThreshold),
    cibil_threshold(borderline, BorderlineThreshold),
    Income >= IncomeThreshold,
    CIBIL < BorderlineThreshold.


/* ================================================================
   LOW-INCOME PATH
   Annual Income < Rs. 5,00,000
   ================================================================ */

/*
   Income from Rs. 3,00,000 to below Rs. 5,00,000:
   CIBIL >= 750 -> APPROVED (With Co-Signer)
*/
low_income_decision(
    Income, CIBIL, _Defaults, _Employment, approved_with_cosigner
) :-
    income_threshold(middle, MiddleIncomeThreshold),
    income_threshold(high, HighIncomeThreshold),
    cibil_threshold(excellent, CibilThreshold),
    Income >= MiddleIncomeThreshold,
    Income < HighIncomeThreshold,
    CIBIL >= CibilThreshold.


/*
   Income from Rs. 3,00,000 to below Rs. 5,00,000:
   CIBIL < 750 -> REJECTED.
*/
low_income_decision(
    Income, CIBIL, _Defaults, _Employment, rejected
) :-
    income_threshold(middle, MiddleIncomeThreshold),
    income_threshold(high, HighIncomeThreshold),
    cibil_threshold(excellent, CibilThreshold),
    Income >= MiddleIncomeThreshold,
    Income < HighIncomeThreshold,
    CIBIL < CibilThreshold.


/* Income below Rs. 3,00,000 -> REJECTED. */
low_income_decision(
    Income, _CIBIL, _Defaults, _Employment, rejected
) :-
    income_threshold(middle, MiddleIncomeThreshold),
    Income < MiddleIncomeThreshold.


/* ================================================================
   MAIN DECISION PREDICATE
   ================================================================ */

/*
   Select exactly one of the two top-level paths according to the
   first decision-tree question: Annual Income >= Rs. 5,00,000?
*/
loan_decision(Income, CIBIL, Defaults, Employment, Decision) :-
    income_threshold(high, IncomeThreshold),
    Income >= IncomeThreshold,
    high_income_decision(
        Income, CIBIL, Defaults, Employment, Decision
    ).

loan_decision(Income, CIBIL, Defaults, Employment, Decision) :-
    income_threshold(high, IncomeThreshold),
    Income < IncomeThreshold,
    low_income_decision(
        Income, CIBIL, Defaults, Employment, Decision
    ).


/* ================================================================
   INPUT VALIDATION
   ================================================================ */

/* Annual income must be a non-negative number. */
valid_income(Income) :-
    number(Income),
    Income >= 0.

/* CIBIL score must be a non-negative number. */
valid_cibil(CIBIL) :-
    number(CIBIL),
    CIBIL >= 0.

/* Employment duration must be a non-negative number. */
valid_employment(Employment) :-
    number(Employment),
    Employment >= 0.

/* Previous defaults must be exactly yes or no. */
valid_default(no).
valid_default(yes).


/* ================================================================
   USER INPUT
   The prompts follow the assignment's sample syntax.
   SWI-Prolog's read/1 expects the entered value to be terminated
   with a full stop, e.g. 900000.
   ================================================================ */

/* Read and validate annual income. */
get_income(Income) :-
    repeat,
    write('Enter Annual Income (numeric value): '),
    read(Input),
    (
        valid_income(Input)
        ->
        Income = Input,
        !
        ;
        write('Invalid income. Please enter a non-negative numeric value.'),
        nl,
        fail
    ).


/* Read and validate CIBIL score. */
get_cibil(CIBIL) :-
    repeat,
    write('Enter CIBIL Score (numeric value): '),
    read(Input),
    (
        valid_cibil(Input)
        ->
        CIBIL = Input,
        !
        ;
        write('Invalid CIBIL score. Please enter a non-negative numeric value.'),
        nl,
        fail
    ).


/* Read and validate previous-default status. */
get_defaults(Defaults) :-
    repeat,
    write('Enter Any Past Defaults? (yes/no): '),
    read(Input),
    (
        valid_default(Input)
        ->
        Defaults = Input,
        !
        ;
        write('Invalid input. Please enter yes or no.'),
        nl,
        fail
    ).


/* Read and validate employment duration. */
get_employment(Employment) :-
    repeat,
    write('Enter Employment History Duration in years (numeric value): '),
    read(Input),
    (
        valid_employment(Input)
        ->
        Employment = Input,
        !
        ;
        write('Invalid employment duration. Please enter a non-negative numeric value.'),
        nl,
        fail
    ).


/* ================================================================
   OUTPUT
   ================================================================ */

display_decision(approved) :-
    write('Final Decision: APPROVED'),
    nl.

display_decision(approved_lower_credit_limit) :-
    write('Final Decision: APPROVED (Lower Credit Limit)'),
    nl.

display_decision(approved_with_cosigner) :-
    write('Final Decision: APPROVED (With Co-Signer)'),
    nl.

display_decision(rejected) :-
    write('Final Decision: REJECTED'),
    nl.


/* ================================================================
   MAIN USER INTERFACE
   ================================================================ */

/*
   Required user-facing predicate:
       ?- evaluate_loan.
*/
evaluate_loan :-
    nl,
    write('--- Bank Loan Approval Expert System ---'),
    nl,
    get_income(Income),
    get_cibil(CIBIL),
    get_defaults(Defaults),
    get_employment(Employment),
    loan_decision(
        Income, CIBIL, Defaults, Employment, Decision
    ),
    display_decision(Decision).
