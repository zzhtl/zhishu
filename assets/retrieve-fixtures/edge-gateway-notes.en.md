# Edge gateway operations notes (synthetic)

> Synthetic material written for the zhishu retrieval evaluation. The gateway, its error codes and its version numbers are invented and do not describe a real product, vendor or incident.

## Error code reference

### Upstream errors

- GW-1001: the gateway could not open a TCP connection to the upstream within `upstream.connect-timeout` (default 2 s). Check that the upstream pods are ready and that kube-proxy has programmed the service rules on this node.
- GW-1002: the upstream closed the connection before sending a response. The usual cause is an upstream idle timeout that is shorter than `upstream.keepalive-timeout`; keep the gateway value at least 5 seconds below the upstream value.
- GW-1003: the upstream did not finish its response within `upstream.read-timeout`.

### Client errors

- GW-4013: the request body is larger than `request.max-body-size` (default 8 MiB); the client receives HTTP 413.
- GW-4290: the local token bucket of the gateway rejected the request; the client receives HTTP 429 with a Retry-After header.

### TLS errors

- GW-2040: the TLS handshake with the client failed, most often because the client offered only protocol versions that are disabled by `tls.min-version`.
- GW-2041: the configured certificate chain is incomplete; append the intermediate certificate to the chain file.

## Release notes

### 3.10.2

Fixes the memory growth of 3.10.0 and 3.10.1 when clients reset HTTP/2 streams. Upgrading from any 3.10 release is recommended; no configuration change is required.

### 3.9.7

Last release of the 3.9 line. In this line `upstream.keepalive-timeout` defaults to 75 seconds; from 3.10.0 the default is 60 seconds.

### Upgrade from 3.8

Before upgrading, rename the key `timeouts.upstream` in edge-gateway.yaml to `upstream.read-timeout`. Releases from 3.10.0 refuse to start with the old key and log GW-0007 unknown configuration key.

## Routing through Kubernetes services

The gateway reaches upstreams through Kubernetes Service virtual IPs. On every node kube-proxy programs iptables or IPVS rules that translate the virtual IP to a ready pod. If GW-1001 appears only on some nodes, compare the KUBE-SVC rules from iptables-save with those of a healthy node; a stuck kube-proxy keeps stale rules after pods move.

## Capacity planning

Run at least 2 replicas in different zones. One replica with 3 worker processes handles about 10 000 concurrent connections and 20 000 requests per second for small responses. Keep CPU below 60 percent at peak so that one zone can fail without overloading the others.

## Reverse proxy headers

As a reverse proxy the gateway adds X-Forwarded-For, X-Forwarded-Proto and X-Request-Id to every upstream request. Upstreams should trust these headers only from the addresses of the gateway, never from arbitrary clients.
