# CyberShield prediction test | 18 December 2026

## Single Gemini request verified at 16:33 Singapore time

The live curl test returned HTTP 200 in 1.79 seconds. The SDK made one generation call for the OTP example. Python split the reply on `|` and returned both fields.

- **Evaluation** “The classifier indicates a moderate phishing probability of 0.62, which moderately supports the phishing label with some remaining uncertainty.”
- **Recommendation** “Verify the communication independently through a trusted official channel without interacting with any links.”

Local tests verified whitespace trimming and four malformed replies. Each malformed reply left both AI fields null and preserved the local prediction without retrying.

## Resolved at 16:28 Singapore time

Google returned HTTP 400 INVALID_ARGUMENT because the 8-second deadline was below the 10-second minimum. Raising the timeout to 12 seconds restored both Gemini responses with the existing key. Server logs now include the upstream status and a shortened error message with the configured key redacted.

Two live curl checks passed. The first took 3.07 seconds and described a 62% phishing score as low risk. After clarifying the prompt, the same OTP example returned HTTP 200 in 2.23 seconds with both fields populated.

- **Evaluation** "The phishing probability of 0.62 favors a phishing classification, though this score near 0.5 reflects moderate uncertainty in the result."
- **Recommendation** "As this message appears suspicious, independently verify its authenticity by contacting the purported organization through a known, trusted channel."

## Earlier tests before the fix

**Live retest at 16:15 Singapore time.** Flask loaded API_KEY and selected gemini-3.5-flash-lite. One curl request with the OTP message below returned HTTP 200 in 1.46 seconds. Both Gemini calls raised ClientError, so the response matched the JSON below. The logs did not include the upstream status code or reason.

The earlier run used no API key. It used the trained phishing_model.joblib, Flask on a temporary loopback port, curl.exe and google-genai 3.11.1.

## Curl result

The following equivalent command uses the default Flask port and Bash quoting.

```bash
curl -fsS http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"message":"Verify your account and send your OTP now"}'
```

HTTP 200 returned the local prediction and both unavailable AI fields.

```json
{
  "is_phishing": true,
  "label": "phishing",
  "confidence": 0.6219613713667418,
  "phishing_probability": 0.6219613713667418,
  "ai_evaluation": null,
  "ai_recommendation": null
}
```

## Additional checks in the same run

- With simulated SDK responses, curl returned HTTP 200. Both distinct prompts targeted gemini-3.5-flash-lite and contained exactly the four classifier values as JSON. The input text was absent. Each reply reached its intended field.
- When the simulated evaluation timed out, curl returned HTTP 200 with a null evaluation, the successful recommendation and the original prediction.
- A blank message returned HTTP 400 in the Flask test client without invoking Gemini.

## Neutral text limitation

The local model labeled “Lunch is at noon.” as phishing with 50.33% phishing probability. This is a borderline false positive. Gemini only sees the scores and label, so it can express uncertainty but cannot independently recognize the lunch message as neutral.

The simulated checks establish response handling only.
