# Does the length of a benchmark change a launch decision?

A short onboarding run appeared to disagree with the longer Qwen4 result. In the original eight-client trials, all seven misses per 48 requests were among the first eight arrivals. The first 16-request exercise also had seven misses. This motivated a new experiment. Those pilot observations are excluded from the comparison.

## Design recorded before the follow-up

Use six new prompt blocks, 101 through 106. In each, run 16, 48 and 192 scored requests on a single warm Qwen4 GSQ-IQ3 process in llama.cpp. Use all six permutations of the three run lengths once, in a seeded order. Hold the model, eight closed-loop clients, eight active slots, 192 input tokens, 96 output tokens, cache policy, eight warmups per trial and local endpoint fixed. Tokenize the longest prompt list once per block, then use its first N requests in each condition. Keep every attempt.

The primary contrast is the paired change in share meeting **both** first text within 750 ms and average generation within 35 ms per later token, from 16 to 48 requests. Report the 192-request extension and the illustrative 95% release decision separately. Diagnose position effects by splitting the initially dispatched eight requests from subsequent work. Check prompt identity, first-text p95, TPOT p95, misses by position, time and output rate. Only the scored count changes. The device remains warm across runs, so six blocks are repeated observations on one system.

A synchronized first wave could add a fixed number of late replies. Diluting that count would improve the fraction even if no user in the first wave saw a faster response. Alternatively, sustained load could keep adding late replies or thermal drift could dominate. Inspect all blocks before choosing an explanation. The experiment does not identify a kernel or predict real arrivals.
