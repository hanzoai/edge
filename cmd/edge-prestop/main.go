// Command edge-prestop drains the web entrypoint without loading a second
// copy of the Edge compositor into a terminating pod.
package main

import (
	"fmt"
	"os"

	"hanzo.ai/edge/internal/drain"
)

func main() {
	if len(os.Args) != 1 {
		fmt.Fprintln(os.Stderr, "usage: edge-prestop")
		os.Exit(2)
	}
	if err := drain.PreStop(); err != nil {
		fmt.Fprintln(os.Stderr, "edge web drain:", err)
		os.Exit(1)
	}
}
