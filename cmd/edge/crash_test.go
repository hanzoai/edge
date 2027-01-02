package main

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestKeepCrash(t *testing.T) {
	if path := os.Getenv("CRASH_FILE"); path != "" {
		if err := keepCrash(path); err != nil {
			os.Exit(1)
		}
		go panic("boom in a goroutine")
		select {}
	}
	path := filepath.Join(t.TempDir(), "termination-log")
	if err := os.WriteFile(path, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(os.Args[0], "-test.run=^TestKeepCrash$")
	cmd.Env = append(os.Environ(), "CRASH_FILE="+path)
	var exit *exec.ExitError
	if err := cmd.Run(); !errors.As(err, &exit) || exit.ExitCode() != 2 {
		t.Fatalf("child ended with %v, want exit code 2", err)
	}
	got, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"panic: boom in a goroutine", "goroutine "} {
		if !strings.Contains(string(got), want) {
			t.Fatalf("termination log lacks %q: %s", want, got)
		}
	}
}

func TestKeepError(t *testing.T) {
	path := filepath.Join(t.TempDir(), "termination-log")
	if err := keepError(path, errors.New("no")); err == nil {
		t.Fatal("created a missing file")
	}
	if err := os.WriteFile(path, []byte("old text"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := keepError(path, errors.New("zt plane: gone")); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(path); string(got) != "zt plane: gone" {
		t.Fatalf("got %q", got)
	}
}
