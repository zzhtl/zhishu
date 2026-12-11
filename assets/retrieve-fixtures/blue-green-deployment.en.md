# Blue-green deployment runbook (synthetic)

This runbook is synthetic text written for retrieval evaluation. It describes a generic blue-green deployment of a stateless web service behind a load balancer. Host names, ports, commands and numbers are invented examples and do not belong to any real system.

## Environments

Two identical environments, blue and green, run behind the same load balancer. Only one of them receives production traffic at a time; the other is idle or holds the next release. Each environment has its own autoscaling group, its own configuration bundle and its own health endpoint on port 8081. Shared state lives outside both environments in the database and the object store, so switching traffic never moves data.

## Pre-switch checklist

Start by confirming which environment is live. The load balancer listener named web-prod shows the active target group; write its name into the deployment ticket before touching anything, because every later step refers to the idle environment by that name.

Deploy the release to the idle environment and wait until every instance reports ready. The health endpoint on port 8081 must return status ok together with the release identifier you just deployed; an instance that still reports the previous identifier is running stale code and must be replaced, not restarted.

Check the configuration bundle of the idle environment against the one that is live. Feature flags, connection strings and timeouts must match unless the release notes name a deliberate change; an unexplained difference is the most common cause of a switch that looks healthy in staging and fails in production. The command bundle-diff --from live --to idle prints every differing key, and the deployment ticket must list each difference together with the reason for it.

Run the database migration check next. Blue-green switching only works when the new release can run against the current schema and the old release can run against the migrated schema. The command migrate-check --mode expand-only fails if any pending migration drops or renames a column, and a failed check stops the deployment.

Migrations that the check allows are applied by the migration job before the switch, never by the application at startup. Wait for the job to report completed, then confirm in the schema history table that the newest entry carries the migration identifier from the release notes. If the job is still running when the deployment window starts, postpone the switch instead of letting the release start against a half-migrated schema.

Warm the idle environment before it takes traffic. Send the replay set of recorded read requests to it for at least ten minutes so that connection pools are filled and caches hold the most frequent keys; a cold environment typically shows a latency spike during its first minutes in production.

Finally, confirm that the on-call engineer for the service is available for the next hour and that no other deployment to a dependency is scheduled in the same window. Overlapping changes make it impossible to tell which one caused an error after the switch.

## Traffic switch procedure

The switch moves traffic gradually from the live environment to the idle one by changing target group weights on the web-prod listener. Each stage holds for a fixed observation period before the next weight change.

Stage one sends five percent of requests to the new environment and holds for fifteen minutes. During the hold, compare the error rate and the p99 latency of both target groups on the deployment dashboard. The new environment may not exceed the old one by more than half a percentage point of errors or by more than twenty percent of p99 latency.

If a limit is breached during stage one, do not adjust the weights by hand to buy time. Go straight to the rollback procedure; a breach at five percent of traffic is cheap to undo and usually points to a configuration difference rather than a load problem. Note the exact minute of the breach in the deployment ticket, because the logs of both target groups are later compared around that minute.

Stage two raises the weight to twenty-five percent and holds for another fifteen minutes. This is the first stage at which background jobs triggered by user requests reach meaningful volume, so also watch the queue depth of the job workers and the number of retries they report.

Background jobs are processed by both environments during the switch, so a job enqueued by the new release may be executed by a worker of the old release. Releases must therefore keep job payloads readable by the previous version. When a release changes a payload format, the release notes must say so, and stage two then holds until the old workers have drained every job of the old format; the job dashboard shows the remaining count per format.

Stage three raises the weight to fifty percent for thirty minutes. At this point both environments serve the same load, which is the best moment to compare resource usage. If CPU usage of the new environment is more than one and a half times that of the old one at equal traffic, pause the switch and investigate before continuing.

Before the last stage, ask the product owner to run the short manual acceptance script on the new environment through the canary host name. The script covers sign-in, search, checkout and the account page, and takes about ten minutes. Automated checks do not replace it, because several past regressions were visual or concerned the order of steps rather than errors.

The last stage moves all traffic to the new environment. Keep the previous environment running and unchanged for at least two hours after the full switch: this is the rollback window, and the previous environment must stay warm so that a rollback is only a weight change. Record the time of the full switch in the deployment ticket; the end of the rollback window is calculated from it.

## Rollback procedure

Roll back when the new environment breaches the error or latency limits at any stage, when an alert fires that the on-call engineer cannot explain within ten minutes, or when the product owner reports a functional regression. Do not try to fix forward during the rollback window.

To roll back, set the weight of the previous target group to one hundred percent on the web-prod listener. Because the previous environment was kept warm, traffic moves within seconds. Confirm on the dashboard that the error rate returns to its earlier level within five minutes.

Tell the incident channel that a rollback is in progress before you change the weights, and post again when the error rate has recovered. Other teams watching their own dashboards otherwise start parallel investigations of the same spike. If the rollback was triggered by an alert, acknowledge the alert only after the error rate has recovered, so that the alert history shows the full duration of the impact.

After traffic is back, freeze the failed environment instead of terminating it. Take a snapshot of its logs and attach the snapshot identifier to the deployment ticket, so the investigation can continue after the instances are recycled. Terminate the failed instances only after the snapshot is confirmed.

If the release included a database migration, check whether the previous release still works against the migrated schema. Expand-only migrations are designed for this, but verify it with the smoke test suite smoke-core before closing the incident. If the smoke tests fail, page the database owner; a contract migration that slipped through the migration check is the most likely cause.

Requests that were in flight on the failed environment when the weights changed may have been interrupted. For idempotent requests the clients retry on their own; for payments and other non-idempotent operations, run the reconciliation report recon-daily --since with the time of the first weight change, and hand every unmatched record to the support team before the end of the day.

Write the rollback summary within one working day. It names the stage at which the problem appeared, the metric that triggered the rollback, and the follow-up items with owners. A release that was rolled back can be deployed again only after its follow-up items are closed.

## Post-switch verification

When the rollback window ends without problems, run the full regression suite against production and compare business metrics such as checkout completions with the same hour of the previous week. Then scale the previous environment down to zero instances but keep its configuration bundle, so the next release can be deployed into it. Close the deployment ticket with the release identifier, the switch times and links to the dashboards that were checked.
