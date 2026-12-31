package drain

import (
	"errors"
	"io"
	"net"
	"os"
	"syscall"
	"time"
)

// The abstract socket is scoped to the pod's private network namespace.
// No filesystem state survives a container restart. Check kernel credentials
// in both directions, including PID visibility across container namespaces.
const address = "@hanzo-edge.web-drain.v1"
const timeout = 2 * time.Second

func trusted(cred *syscall.Ucred) bool {
	return cred != nil && cred.Uid == uint32(os.Geteuid()) && cred.Pid > 0
}

func checkPeer(c *net.UnixConn) error {
	raw, err := c.SyscallConn()
	if err != nil {
		return err
	}
	var cred *syscall.Ucred
	var peerErr error
	if err := raw.Control(func(fd uintptr) {
		cred, peerErr = syscall.GetsockoptUcred(int(fd), syscall.SOL_SOCKET, syscall.SO_PEERCRED)
	}); err != nil {
		return err
	}
	if peerErr != nil {
		return peerErr
	}
	if !trusted(cred) {
		return errors.New("untrusted drain peer")
	}
	return nil
}

func (w *Web) Listen() (io.Closer, error) { return w.listen(address) }

func (w *Web) listen(addr string) (io.Closer, error) {
	ln, err := net.ListenUnix("unix", &net.UnixAddr{Name: addr, Net: "unix"})
	if err != nil {
		return nil, err
	}
	go func() {
		for {
			c, err := ln.AcceptUnix()
			if err != nil {
				return
			}
			w.serve(c)
		}
	}()
	return ln, nil
}

func (w *Web) serve(c *net.UnixConn) {
	defer c.Close()
	if c.SetDeadline(time.Now().Add(timeout)) != nil || checkPeer(c) != nil {
		return
	}
	var request [1]byte
	if _, err := io.ReadFull(c, request[:]); err != nil || request[0] != 'D' {
		return
	}
	w.begin()
	_, _ = c.Write([]byte("OK"))
}

// PreStop flips readiness to 503, retires HTTP/1 keep-alives, signals the
// embedded ZT router to migrate SDK peers, and holds the propagation window
// (default 20s) even if the control exchange fails.
func PreStop() error { return preStop(address, preStopHold()) }

func preStop(addr string, hold time.Duration) error {
	until := time.Now().Add(hold)
	defer func() { time.Sleep(time.Until(until)) }()
	deadline := time.Now().Add(timeout)
	conn, err := net.DialTimeout("unix", addr, timeout)
	if err != nil {
		return err
	}
	defer conn.Close()
	if err = conn.SetDeadline(deadline); err != nil {
		return err
	}
	if err = checkPeer(conn.(*net.UnixConn)); err != nil {
		return err
	}
	if _, err = conn.Write([]byte("D")); err != nil {
		return err
	}
	var ack [2]byte
	if _, err = io.ReadFull(conn, ack[:]); err != nil {
		return err
	}
	if string(ack[:]) != "OK" {
		return errors.New("invalid web drain acknowledgement")
	}
	return nil
}
