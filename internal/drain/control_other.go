//go:build !linux

package drain

import "io"

func (*Web) Listen() (io.Closer, error) { return nil, ErrUnsupported }
func PreStop() error                    { return ErrUnsupported }
