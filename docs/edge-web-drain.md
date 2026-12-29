# Draining Edge web connections on Linux

Use this with the Linux Hanzo Edge binary in the ingress container. The
`zt://ingress` service maps to the `hanzo-ingress` ClusterIP on port 8787.
Removing the pod from the Service affects new dials. A DMZ connection already
bound to that pod can still deliver requests during a plain sleep hook.

## Deployment

First build and verify a pinned image containing both the listener and the
`edge-prestop` executable. Add the environment variable and replace the existing
15-second sleep in the same DaemonSet revision. Preserve the other environment
entries, probes, container settings, and disruption budget. The following is
a fragment of the pod spec.

```yaml
hostNetwork: false
hostPID: false
shareProcessNamespace: false
terminationGracePeriodSeconds: 45
containers:
  - name: ingress
    env:
      - name: EDGE_WEB_DRAIN_ENABLED
        value: "true"
    lifecycle:
      preStop:
        exec:
          command: ["/usr/local/bin/edge-prestop"]
```

The listener is off by default. It requires a `web` entrypoint and one Edge
instance per private pod network namespace. The executable and listener
use the same UID and PID namespace. Both verify the peer UID and PID
visibility using Linux kernel credentials. No TCP port, shell, volume,
Kubernetes API access, or service credential is needed.

The hook disables HTTP/1 keep-alive on the plaintext web server, closing
idle connections and allowing active responses to finish. Requests arriving
during endpoint propagation are still served. The listener and embedded
router stay up until regular SIGTERM. A failed control exchange is bounded
to two seconds and the hook still waits out the original 15-second window.
The remaining termination budget must cover command startup and shutdown.
HTTP/2, hijacked connections, TLS entrypoints and ZT routing remain unchanged.
Persistent requests longer than the termination budget can still be interrupted.
This does not evict a jammed pod or recover a stalled request.

Canary one replica while the other two are healthy. Confirm requests continue
through the other replicas and check for preStop errors during the next
controlled replacement. The operation is one-way for that process. Running
`edge-prestop` by hand retires keep-alive until restart. When rolling back, restore
the sleep hook and remove the opt-in variable together with the image rollback.
