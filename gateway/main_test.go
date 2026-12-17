package main

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func payload() []byte {
	temp := 0.0
	in := request{Model: "control", Prompt: make([]int, 192), Temperature: &temp, MaxTokens: 64, Stream: true, IgnoreEOS: true, Seed: 7}
	in.Options.Usage = true
	b, _ := json.Marshal(in)
	return b
}
func clientRequest(url string, ctx context.Context) *http.Request {
	req, _ := http.NewRequestWithContext(ctx, "POST", url+"/v1/completions", bytes.NewReader(payload()))
	req.Header.Set("X-Lab-ID", "1")
	req.Header.Set("X-Do-Not-Forward", "example")
	return req
}
func TestBoundedAdmission(t *testing.T) {
	for _, test := range []struct {
		name  string
		state string
		code  int
	}{
		{"overload", "rejected", 429}, {"invalid", "invalid", 400}, {"queued", "left_queue", 504},
	} {
		t.Run(test.name, func(t *testing.T) {
			var result span
			g := newGateway("http://127.0.0.1:1", "drain", func(s span) { result = s })
			for len(g.active) < cap(g.active) {
				g.active <- struct{}{}
			}
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			req := clientRequest("", ctx)
			switch test.name {
			case "overload":
				for len(g.inSystem) < cap(g.inSystem) {
					g.inSystem <- struct{}{}
				}
			case "invalid":
				req.Body = io.NopCloser(strings.NewReader(`{"private": 1}`))
			case "queued":
				cancel()
			}
			before := len(g.inSystem)
			w := httptest.NewRecorder()
			g.ServeHTTP(w, req)
			if w.Code != test.code || result.State != test.state || len(g.inSystem) != before {
				t.Fatalf("status %d, span %+v", w.Code, result)
			}
		})
	}
}

func TestDisconnect(t *testing.T) {
	for _, mode := range []string{"drain", "cancel"} {
		t.Run(mode, func(t *testing.T) {
			release := make(chan struct{})
			done := make(chan bool, 1)
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Header.Get("X-Do-Not-Forward") != "" {
					t.Error("header leaked")
				}
				if _, err := io.ReadAll(r.Body); err != nil {
					t.Error(err)
				}
				_, _ = w.Write([]byte("data: first\n\n"))
				w.(http.Flusher).Flush()
				select {
				case <-r.Context().Done():
					done <- true
				case <-release:
					_, _ = w.Write([]byte("data: [DONE]\n\n"))
					done <- false
				case <-time.After(4 * time.Second):
					t.Error("stuck upstream")
				}
			}))
			defer upstream.Close()
			spans := make(chan span, 1)
			g := newGateway(upstream.URL, mode, func(s span) { spans <- s })
			proxy := httptest.NewServer(g)
			defer proxy.Close()
			front, closeRequest := context.WithTimeout(context.Background(), 3*time.Second)
			defer closeRequest()
			res, err := proxy.Client().Do(clientRequest(proxy.URL, front))
			if err != nil {
				t.Fatal(err)
			}
			buf := make([]byte, len("data: first\n\n"))
			_, err = io.ReadFull(res.Body, buf)
			if err != nil || string(buf) != "data: first\n\n" {
				t.Fatalf("incomplete or buffered stream %q", buf)
			}
			closeRequest()
			res.Body.Close()
			if mode == "drain" {
				select {
				case <-done:
					t.Fatal("detached request ended early")
				case <-time.After(60 * time.Millisecond):
				}
				close(release)
			}
			select {
			case killed := <-done:
				if killed != (mode == "cancel") {
					t.Fatal("unexpected upstream cancellation")
				}
			case <-time.After(2 * time.Second):
				t.Fatal("did not release")
			}
			select {
			case s := <-spans:
				want := map[string]string{"drain": "eof", "cancel": "canceled"}[mode]
				if s.State != want || !s.DownstreamClosed || s.UpstreamStatus != 200 || len(g.active) != 0 || len(g.inSystem) != 0 {
					t.Fatalf("bad cleanup %+v", s)
				}
			case <-time.After(time.Second):
				t.Fatal("no trace")
			}
		})
	}
}

func TestNormalCompletionAndNoRedirect(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/redirect" {
			http.Redirect(w, r, "/ok", http.StatusTemporaryRedirect)
			return
		}
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	}))
	defer up.Close()
	for _, path := range []string{"/ok", "/redirect"} {
		var s span
		g := newGateway(up.URL+path, "cancel", func(x span) { s = x })
		w := httptest.NewRecorder()
		g.ServeHTTP(w, clientRequest("", context.Background()))
		if path == "/ok" && (w.Code != 200 || s.State != "eof" || s.DownstreamClosed || w.Body.String() != "data: [DONE]\n\n") {
			t.Fatal(s)
		}
		if path == "/redirect" && (w.Code != 502 || s.UpstreamStatus != 307) {
			t.Fatal("redirect followed")
		}
	}
}
