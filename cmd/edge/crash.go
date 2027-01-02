package main

import (
	"os"
	"runtime/debug"
)

// terminationLog is where Kubernetes reads why a container ended.
const terminationLog = "/dev/termination-log"

// keepCrash copies the runtime's report of a panic or fatal error, from any
// goroutine, to path. It does not create path.
func keepCrash(path string) error {
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_TRUNC, 0)
	if err != nil {
		return err
	}
	defer f.Close() // SetCrashOutput keeps its own descriptor
	return debug.SetCrashOutput(f, debug.CrashOptions{})
}

// keepError writes the error that ends the process to path.
func keepError(path string, cause error) error {
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_TRUNC, 0)
	if err != nil {
		return err
	}
	defer f.Close()
	_, err = f.WriteString(cause.Error())
	return err
}
