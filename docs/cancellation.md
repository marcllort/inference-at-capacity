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
