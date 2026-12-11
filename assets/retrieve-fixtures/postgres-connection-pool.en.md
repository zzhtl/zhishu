# PostgreSQL connection pool sizing (synthetic)

> Synthetic material written for the zhishu retrieval evaluation. It contains general technical guidance only and does not describe a real system, team or incident.

## Purpose

This note explains how the server-side connection limit and the application connection pools interact. It is meant for services that keep a fixed pool per process and run several replicas against one PostgreSQL primary.

## max_connections and server memory

`max_connections` is the hard limit on concurrent client connections accepted by the server. The default is 100 and changing it requires a server restart. A small number of slots, controlled by `superuser_reserved_connections` (default 3), is kept for superusers so that an administrator can still log in when the server is full.

Every connection is served by a separate backend process. An idle backend costs a few megabytes, but an active one can use much more: each sort or hash operation in a query may allocate up to `work_mem`, and a complex query can run several of them at once. Raising `max_connections` from 100 to 1000 therefore does not just add idle processes; under load it multiplies the worst-case memory used by queries, and it increases contention on locks and on the CPU scheduler.

Before raising the limit, measure how many connections are actually executing queries at the same time. In most services the number of truly active connections is far smaller than the number of open ones, and the rest are idle connections held by pools. The better fix is usually to reduce pool sizes or add a transaction-level pooler, not to raise the server limit.

## Sizing the application pool

A useful starting point for the size of one pool is `(number of CPU cores * 2) + effective spindle count`, measured on the database server, not on the application host. For a server with 8 cores and SSD storage this gives a pool of roughly 16 to 20 connections. This number is a starting point for load testing, not a guarantee.

The total across all pools must stay below the server limit. Multiply the per-process pool size by the number of processes and replicas, then add connections used by migrations, cron jobs, monitoring and administrators. If ten replicas each keep a pool of 20, they alone need 200 connections, which already exceeds the default `max_connections` of 100.

When many short-lived clients need to share the database, put PgBouncer in transaction pooling mode in front of the server. Clients then hold a server connection only for the duration of a transaction. Session state such as temporary tables, advisory locks held across transactions and session-level `SET` commands does not survive across transactions in this mode, so check the application before enabling it.

## Diagnosing pool exhaustion

Pool exhaustion appears on the application side as requests waiting for a connection until a timeout, for example an error like "timeout waiting for connection from pool". On the server side, the client receives `FATAL: sorry, too many clients already` with SQLSTATE 53300 when the hard limit is reached, or `remaining connection slots are reserved for non-replication superuser connections` when only the reserved slots remain.

Start with the server view. Group `pg_stat_activity` by `state` and `application_name` to see which service holds connections and whether they are `active`, `idle` or `idle in transaction`. Many `idle` connections mean pools are oversized; many `idle in transaction` connections mean the application opened a transaction and stopped using it without committing or rolling back.

Then check the application view: the pool's maximum size, the number of connections in use, and the time requests spend waiting. If the pool is full while the database shows mostly idle sessions, connections are probably leaking: some code path borrows a connection and never returns it, for example an early return or an exception path that skips the release.

## Idle transactions and leaks

A transaction left open blocks vacuum from removing old row versions and can hold locks that make other queries wait. Set `idle_in_transaction_session_timeout` so that the server terminates sessions that stay idle inside a transaction for too long, and set `statement_timeout` to bound individual queries.

In application code, make connection release structural: use the language's scoped construct, such as `try`/`finally`, `defer`, a context manager or a value whose `Drop` returns the connection, so every return path releases it. Most pools can also log a stack trace when a connection is held longer than a leak detection threshold, which shows exactly where it was borrowed.

## Monitoring checklist

- Alert when connections in use exceed 80 percent of `max_connections` minus the reserved slots.
- Track pool wait time and the number of waiting requests per service, not only the pool size.
- Track the count of `idle in transaction` sessions and the age of the oldest transaction.
- After changing pool sizes, repeat the same load test and compare latency percentiles and error rates.
