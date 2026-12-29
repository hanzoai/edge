//go:build !linux

package drain

import (
	"errors"
	"io"
)

var errUnsupported = errors.New("edge preStop requires Linux pod namespaces")

func (*Web) Listen() (io.Closer, error) { return nil, errUnsupported }
func PreStop() error                    { return errUnsupported }
