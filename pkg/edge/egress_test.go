package edge

import "testing"

func TestParseKernelSwapDisabled(t *testing.T) {
	hdr := []byte("Filename\t\t\t\tType\t\tSize\t\tUsed\t\tPriority\n")
	active := append(append([]byte{}, hdr...), []byte("/swapfile file 4194300 0 -2\n")...)

	if !parseKernelSwapDisabled([]byte("MemTotal: 20498604 kB\nSwapTotal:             0 kB\n"), hdr) {
		t.Fatal("expected true when SwapTotal==0 and /proc/swaps has header only")
	}
	if parseKernelSwapDisabled([]byte("SwapTotal: 1024 kB\n"), hdr) {
		t.Fatal("expected false when SwapTotal > 0")
	}
	if parseKernelSwapDisabled([]byte("SwapTotal: 0 kB\n"), active) {
		t.Fatal("expected false when /proc/swaps lists an active swap device")
	}
	if parseKernelSwapDisabled([]byte("MemTotal: 20498604 kB\n"), hdr) {
		t.Fatal("expected fail-closed false when SwapTotal is absent")
	}
	if parseKernelSwapDisabled([]byte("SwapTotal: 0 kB\n"), nil) {
		t.Fatal("expected fail-closed false when /proc/swaps is empty")
	}
	if !parseMeminfoSwapZero([]byte("MemTotal: 36864000 kB\nSwapTotal:             0 kB\n")) {
		t.Fatal("expected true for CONFIG_SWAP=n (SwapTotal==0 without /proc/swaps)")
	}
	if parseMeminfoSwapZero([]byte("SwapTotal: 4096 kB\n")) {
		t.Fatal("expected false when SwapTotal > 0")
	}
}
