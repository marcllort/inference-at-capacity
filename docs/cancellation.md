# When the customer closes the tab

A customer starts drafting a reply, sees a few words and leaves. Does the user’s departure free room for the next draft? A device utilization chart cannot answer this. Compare what the client saw, how long the gateway kept the request and how much work the engine counted.

## Contract fixed before capture

The [small Go server](../gateway/main.go) accepts one synthetic workload on loopback. It admits up to four active streams and twelve waiters, bounds request size and lifetime, validates a typed token-ID request and forwards neither credentials nor arbitrary headers. A full queue returns HTTP 429. The upstream destination is fixed and redirects are disabled. The fixture has no public interface, authentication, user content, durable storage or retries. Keep it local.

- **Drain** simulates a common integration mistake. After admission the HTTP client continues to consume the upstream body until EOF or the 45-second deadline, including after a downstream disconnect.
- **Cancel** retains the incoming request context on the upstream request. A disconnect cancels that context. A failed write or flush also ends the handler, closes the body and releases admission. The absolute timeout stays in force. Both policies honor cancellation while waiting.

Only the propagation policy changes. Use one warmed vLLM process with the reconstructed FP16 control, eager execution and automatic prefix caching disabled. Start a fresh gateway for each wave. Three streams request 384 tokens each, then deliberately close after 16 non-empty text events. Four more users arrive at +600 ms requesting 64 tokens each. All prompts are 192 tokens. Use one unscored pair then eight measured pairs with balanced order, matching token IDs across policies. No arrival time depends on an earlier response.

A follower qualifies if the first non-empty text arrives within **750 ms of its scheduled arrival**. Each scheduled arrival counts once. The gateway records admission wait and first upstream body read separately. The first bytes might contain metadata. The client records actual text. The three early exits are excluded from the count of completed followers but their work is charged. Record any wave where a customer exits after followers have begun. Treat that as part of the timing evidence.

Measure generation using the change in `vllm:generation_tokens_total` between stable, drained windows. Subtract the four verified 64-token completions to attribute the remainder to the three short-lived sessions. The first 16 text events cannot be equated to exactly 16 model tokens. Work can continue between sampling and cancellation. Compare counted terminal reasons with gateway spans. Neither a client-side EOF nor a 200 response header establishes that the GPU stopped.

Charge board energy between the first and last host-side sample surrounding the client requests and the last gateway span. This window excludes launch, readiness and the final wait for metric settlement. A last cancellation can be processed after the edge closes. The token delta includes the full settlement period. The $1 per GPU-hour example uses timed waves and excludes idle time between waves.

## What changed for the next customers

![First seven requests from each policy, showing service, admission wait and time after a customer leaves](../figures/spans.png)

| During eight waves per policy | Drain | Forward cancellation |
| --- | ---: | ---: |
| Early exits, all before followers | 24 | 24 |
| Gateway cancellation spans | 0 | 24 |
| Server abort counter delta | 0 | 0 |
| Missing server terminal increments | 0 | 24 |
| Generated tokens for the early exits | 9,216 | 384 |
| Followers within 750 ms | 8/32 | 32/32 |
| Pooled p95 admission wait | 4,905 ms | 0.095 ms |
| Pooled p95 first text | 4,982 ms | 81 ms |
| Pooled p95 completion | 6,538 ms | 1,626 ms |
| Whole-board joules per completed follower | 600 | 134 |
| Illustrative GPU cost per 1,000 completed followers | $0.662 | $0.154 |

For every pair, forwarding cancellation saved **1,104 counted generated tokens** and got **three more followers** under the first-text limit. All 64 followers finished. All 48 sessions that deliberately left had already seen HTTP 200. The drain policy kept three of the four upstream permits. One follower could start immediately and the others waited for a permit. The short downstream transfers under cancellation left room for all four. An increase to the gateway concurrency limit would be a different experiment.

![Per-wave tokens charged to abandoned requests and first-text p95 for four followers](../figures/disconnect.png)

Follower output totaled 2,048 tokens in each arm. Total generation across all sessions fell from 11,264 to 2,432. The server counts work processed by its metrics path. Unreported in-flight work may still occur. These waves intentionally have three exits per seven arrivals and a small, saturated gate. Real savings require actual abandonment rates, output lengths, batching effects and enough spare demand to reuse the time. Releasing a reservation faster will not automatically lower a fixed instance bill. The eight pairs describe repeatability under this stress case. Within-wave p95 is nearly the maximum of four people.

[Raw clients](../results/gateway/clients.jsonl) · [Gateway spans](../results/gateway/gateway.jsonl) · [Drained counters and energy](../results/gateway/waves.jsonl) · [Pair differences](../results/disconnect-pairs.csv) · [Pooled results](../results/disconnect.csv)

## Replay

From the repository root, run [the FP16 eager server](repeat.md) and its chat behavior check. Use a fresh process, no other clients, a free loopback port 18642 and the same GPU. No Go module downloads are needed. The reference build used Go 1.27.5, linux/amd64. The race detector requires a C toolchain.

```bash
mkdir -p scratch
(
  cd gateway
  go test -race -count=3 ./...
  go vet ./...
  CGO_ENABLED=0 go build -trimpath -buildvcs=false -o ../scratch/gateway .
)
python gateway/capture.py --binary scratch/gateway --out scratch/disconnect
python gateway/report.py --root scratch/disconnect --dest scratch
```

[Workload](../gateway/design.py) · [Client and engine measurements](../gateway/capture.py) · [Offline analysis](../gateway/report.py) · [Go request cancellation](https://pkg.go.dev/net/http#Request.Context) · [vLLM metrics](https://docs.vllm.ai/en/latest/design/metrics/)

## A counter that failed its own smoke test

Before the first measured pair, the collector required seven increments of `vllm:request_success_total` across length and abort. The cancellation warmup timed out at that check. A diagnostic repeat counted all 1,344 prompt tokens, four lengths, zero aborts and 304 generated tokens. All three gateway cancellation spans were present. There were no measured pairs in that attempt.

I changed the **instrumentation check** before collecting the paired series. Require a fully drained service, three consecutive equal counter comparisons 200 ms apart, all seven prompts, all completed streams accounted for, and no extra terminal events. Bound the missing terminal count by canceled gateway spans and publish it separately. The offline checks reject incomplete inputs, dropped followers and unexpected errors. A missing terminal increment never gets reclassified as a server-reported abort.

There is a plausible explanation in the pinned vLLM source. [The abort path removes request state](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/output_processor.py#L667-L697). [Subsequent output can then be ignored](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/output_processor.py#L792-L799) before the [normal finished-request tracking path](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/output_processor.py#L904-L915). [The metrics logger](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/metrics/loggers.py#L1303-L1309) increments that counter from finished-request records. We did not instrument every internal transition. A production dashboard should reconcile arrivals, visible responses, disconnects, active work and token consumption across the whole request path.
