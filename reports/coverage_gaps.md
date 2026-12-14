# Coverage after real-data cleanup

Removed fabricated applicant journeys and applicant mutations from chatbot, prediction, explanation, logging, cleaner and feature tests. Remaining mathematical and parser examples are unit inputs, not applicant records or decision evidence. The grading workflow fits the supplied records without resampling.

Real-data checks cover three outcomes, same-source price edit, retained down payment, prediction IDs/probabilities and audit/UI masking. Deliberately unseen categories, impossible amounts, fabricated contact details, exact mocked threshold boundaries, generated-ID collisions, forced model failures and arbitrary outcome-changing edits lack source-backed verification. No replacement result is claimed for those gaps.

The earlier 189-test result and subsequent test counts are historical. The current local suite is recorded in verification_current.json. AppTest provides automated functional verification. Official holdout scoring and human timing remain pending.

The local suite covers SQLite persistence, fault recovery, local Admin authentication and browser-session isolation. Audit faults are injected at the storage layer during real-data journeys. Current binary outcomes supersede the earlier three-outcome scenarios.

Ages above 60 exist in the supplied file. Recorded positive loans span INR 16,569–286,847 and LTV tops out at 99.6%, so loan-limit, over-100% LTV and fully funded purchase journeys lack source-backed examples. The supplied file contains no contact identities or second verified quotation for a changed price.
