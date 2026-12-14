# Real-data scenarios

```json
{
  "cases": [
    {
      "case": "approve",
      "decision": "approve",
      "probability": 0.018585035584063922,
      "source": "model",
      "verification_required": false,
      "verification_codes": []
    },
    {
      "case": "decline",
      "decision": "decline",
      "probability": 0.1765415139480126,
      "source": "model",
      "verification_required": false,
      "verification_codes": []
    },
    {
      "case": "approve_with_verification",
      "decision": "approve",
      "probability": 0.04449198060965277,
      "source": "policy+model",
      "verification_required": true,
      "verification_codes": [
        "NO_OWN_INCOME"
      ]
    }
  ],
  "selection": "Supplied records with masked identifiers. Price and down payment reconstructed from loan amount and LTV. All source labels are APPROVED.",
  "parity": "Matches baseline captured before applicant UI changes at absolute probability tolerance 1e-12.",
  "verified_at": "2026-11-18T07:17:43.834732+00:00",
  "dataset_sha256": "5b0d329d9ebaaa81ab0e030f7d97093cc4d27be8eadbefba5f7436985446fd6b",
  "model_sha256": "948bc1b7438f43f8d750775ef6d29948d8d5c12dcceafd21fec7b3af59fcc39c",
  "edit": "Re-entered the source-reconstructed price. All other answers were retained."
}
```
