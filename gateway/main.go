// Loopback-only streaming experiment. This gateway accepts only the lab contract.
// All observability records contain relative durations and bounded synthetic IDs.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"strconv"
	"sync"
	"time"
)

const (
	maxActive   = 4
	maxWaiting  = 12
	maxLifetime = 45 * time.Second
	target      = "http://127.0.0.1:18641/v1/completions"
)

type request struct {
	Model       string   `json:"model"`
	Prompt      []int    `json:"prompt"`
	Temperature *float64 `json:"temperature"`
	MaxTokens   int      `json:"max_tokens"`
	Stream      bool     `json:"stream"`
	Options     struct {
		Usage bool `json:"include_usage"`
	} `json:"stream_options"`
	IgnoreEOS bool `json:"ignore_eos"`
	Seed      int  `json:"seed"`
}

func valid(r *request) bool {
	if r.Model != "control" || len(r.Prompt) != 192 || r.Temperature == nil || *r.Temperature != 0 ||
		!(r.MaxTokens == 64 || r.MaxTokens == 384) || !r.Stream || !r.Options.Usage || !r.IgnoreEOS || r.Seed != 7 {
		return false
	}
	for _, id := range r.Prompt {
		if id < 0 || id >= 151936 {
			return false
		}
	}
	return true
}

type span struct {
	ID               int     `json:"i"`
	Mode             string  `json:"mode"`
	State            string  `json:"state"`
	Wait             float64 `json:"wait_ms"`
	FirstBody        float64 `json:"first_body_ms"`
	Finished         float64 `json:"finished_ms"`
	DownstreamClosed bool    `json:"downstream_closed"`
	UpstreamStatus   int     `json:"upstream_status"`
}

type gateway struct {
	url              string
	mode             string
	inSystem, active chan struct{}
	consumer         func(span)
	client           *http.Client
}

func newGateway(url, policy string, sink func(span)) *gateway {
	if policy != "cancel" && policy != "drain" {
		panic("unsupported policy")
	}
	tr := &http.Transport{Proxy: nil, DisableCompression: true, MaxIdleConnsPerHost: maxActive, MaxConnsPerHost: maxActive, IdleConnTimeout: time.Minute, ResponseHeaderTimeout: 30 * time.Second}
	return &gateway{url: url, mode: policy, inSystem: make(chan struct{}, maxWaiting+maxActive),
		active: make(chan struct{}, maxActive), consumer: sink,
		client: &http.Client{Transport: tr, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}}
}
func ms(start time.Time) float64 { return float64(time.Since(start).Microseconds()) / 1000 }

func (g *gateway) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	start := time.Now()
	if r.Method != "POST" || r.URL.Path != "/v1/completions" {
		http.NotFound(w, r)
		return
	}
	id, err := strconv.Atoi(r.Header.Get("X-Lab-ID"))
	if err != nil || id < 0 || id > 6 {
		http.Error(w, "invalid lab id", 400)
		return
	}
	s := span{ID: id, Mode: g.mode, State: "invalid"}
	defer func() {
		s.Finished = ms(start)
		s.DownstreamClosed = s.DownstreamClosed || r.Context().Err() != nil
		g.consumer(s)
	}()
	select {
	case g.inSystem <- struct{}{}:
		defer func() { <-g.inSystem }()
	default:
		s.State = "rejected"
		w.Header().Set("Retry-After", "1")
		http.Error(w, "queue full", 429)
		return
	}
	body := http.MaxBytesReader(w, r.Body, 8192)
	dec := json.NewDecoder(body)
	dec.DisallowUnknownFields()
	var input request
	if dec.Decode(&input) != nil || dec.Decode(new(any)) != io.EOF || !valid(&input) {
		http.Error(w, "invalid synthetic request", 400)
		return
	}
	// Re-serialize the typed object. Client headers, tracing identifiers and unrecognized
	// payloads never reach the upstream server.
	payload, _ := json.Marshal(input)
	deadline := start.Add(maxLifetime)
	queueCtx, stop := context.WithDeadline(r.Context(), deadline)
	defer stop()
	select {
	case <-queueCtx.Done():
		s.State = "left_queue"
		http.Error(w, "left queue", 504)
		return
	case g.active <- struct{}{}:
		defer func() { <-g.active }()
	}
	s.Wait = ms(start)
	if queueCtx.Err() != nil {
		s.State = "left_queue"
		return
	}

	// The only policy change. Never detach requests waiting for admission, and
	// always enforce an absolute deadline, even when simulating wasted work.
	parent := r.Context()
	if g.mode == "drain" {
		parent = context.WithoutCancel(parent)
	}
	ctx, cancel := context.WithDeadline(parent, deadline)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, "POST", g.url, bytes.NewReader(payload))
	if err != nil {
		s.State = "bad_target"
		http.Error(w, "unavailable", 502)
		return
	}
	req.Header.Set("Content-Type", "application/json")
	result, err := g.client.Do(req)
	if err != nil {
		s.State = terminal(ctx)
		http.Error(w, "upstream error", 502)
		return
	}
	defer result.Body.Close()
	s.UpstreamStatus = result.StatusCode
	if result.StatusCode != 200 {
		s.State = "upstream_error"
		http.Error(w, "bad upstream response", 502)
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(http.StatusOK)
	flush := http.NewResponseController(w)
	buf := make([]byte, 16*1024)
	for {
		n, readErr := result.Body.Read(buf)
		if n > 0 {
			if s.FirstBody == 0 {
				s.FirstBody = ms(start)
			}
			if !s.DownstreamClosed {
				_, writeErr := w.Write(buf[:n])
				if writeErr == nil {
					writeErr = flush.Flush()
				}
				if writeErr != nil || r.Context().Err() != nil {
					s.DownstreamClosed = true
					if g.mode == "cancel" {
						s.State = "canceled"
						return
					}
				}
			}
		}
		if readErr != nil {
			if errors.Is(readErr, io.EOF) {
				s.State = "eof"
			} else {
				s.State = terminal(ctx)
			}
			return
		}
	}
}
func terminal(ctx context.Context) string {
	if errors.Is(ctx.Err(), context.Canceled) {
		return "canceled"
	}
	if errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return "deadline"
	}
	return "upstream_error"
}

func main() {
	mode := flag.String("policy", "", "cancel or drain")
	flag.Parse()
	if *mode != "cancel" && *mode != "drain" {
		fmt.Fprintln(os.Stderr, "choose -policy=cancel or -policy=drain")
		os.Exit(2)
	}
	var lock sync.Mutex
	enc := json.NewEncoder(os.Stdout)
	sink := func(s span) {
		lock.Lock()
		defer lock.Unlock()
		if enc.Encode(s) != nil {
			os.Exit(3)
		}
	}
	g := newGateway(target, *mode, sink)
	mux := http.NewServeMux()
	mux.Handle("/v1/completions", g)
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(204) })
	srv := &http.Server{Addr: "127.0.0.1:18642", Handler: mux, MaxHeaderBytes: 8192, ReadHeaderTimeout: 2 * time.Second, ReadTimeout: 4 * time.Second, WriteTimeout: maxLifetime + time.Second, IdleTimeout: 30 * time.Second}
	if err := srv.ListenAndServe(); err != nil {
		fmt.Fprintln(os.Stderr, "could not serve on loopback")
		os.Exit(1)
	}
}
