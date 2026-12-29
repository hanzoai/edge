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
HTTP/2, hijacked connections and TLS entrypoints remain unchanged.
Persistent requests longer than the termination budget can still be interrupted.
This does not evict a jammed pod or recover a stalled request.

Canary one replica while the other two are healthy. Confirm requests continue
through the other replicas and check for preStop errors during the next
controlled replacement. The operation is one-way for that process. Running
`edge-prestop` by hand retires keep-alive until restart. When rolling back, restore
the sleep hook and remove the opt-in variable together with the image rollback.

## Embedded router

In a unified Edge process with ingress and ZT enabled, the same
`EDGE_WEB_DRAIN_ENABLED=true` switch also links the embedded router to the
web hook. Build with the admission-aware SDK and ZT module first. Upgrade
dialing clients before relying on the hint. No new control endpoint or
credential is needed.

After disabling web keep-alives, the authenticated hook closes the router
signal once, before acknowledging preStop. Acknowledgement confirms the
local signal only. The router makes a best-effort notification on capable
authenticated channels during the existing propagation window. A receiving
SDK prefers another open channel already authorized for that session for up
to 45 seconds. Older clients and clients without another usable channel can
continue using this router. Existing circuits stay open until normal shutdown.
No terminator precedence, controller state or transit route is changed.
Direct termination without preStop does not initiate this handoff.

## Embedded Status

Edge reads `EDGE_STATUS_CONFIG` every 30 seconds when the file has changed.
Successful reloads keep the loopback listener and retain history for matching
endpoint keys. Invalid updates leave the previous configuration serving. Fix
the file before a restart because the next process needs a valid configuration.
Edge pins the listener to `EDGE_STATUS_LISTEN` and ignores the YAML address
and port. Stage a new instance for storage, listener, TLS mode or read buffer
changes. The optional HTTPS listener requires TLS 1.3.

Check `/`, `/health` and `/v1/status/endpoints/statuses` through the same
route clients use. Confirm an existing endpoint retains its results and gains
a new sample after the next interval. Keep the previous image and configuration
available until the replacement passes these checks with connections already
open. If any check fails, stop the rollout and keep traffic on the last
verified instances.
