# Decision records

1. **Leakage control** — Context: refund and final delivery duration are post-order outcomes. Decision: exclude `refund_issued` and `delivery_time_min` from cancellation features. Consequence: lower but more honest order-time performance.
2. **Threshold selection** — Context: false negatives cost INR 120 and false positives INR 15. Decision: choose threshold using out-of-fold training probabilities. Consequence: operating point reflects stated business costs without test leakage.
3. **Local retrieval** — Context: policy corpus is small and offline resources are required. Decision: use local TF-IDF retrieval and explicit refusal threshold. Consequence: reproducible without a paid LLM API, but weaker semantic recall.

## Risk register

| Risk | Impact | Mitigation |
|---|---|---|
| Synthetic-to-real domain shift | High | Validate on representative production data before launch |
| False cancellation flags | Medium | Human confirmation; monitor precision and cost |
| Unsupported policy answer | High | Retrieval threshold, citations/source IDs, refusal |
| Personal data in logs | High | Do not log raw requests; redact output |
