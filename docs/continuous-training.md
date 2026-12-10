# Continuous training rollout

The existing training job now runs training, exact-version validation, Champion comparison and endpoint reconciliation in one serverless Python task. Legacy standalone jobs remain deployed but CI no longer invokes them. Do not run them concurrently with CT. Production files are unchanged.

The schedule is PAUSED. Before enabling it, verify the Dev job run, model metrics, endpoint readiness, inference logging, alert and existing jobs. The historical Champion trained on all Iris data, so its held-out comparison is biased; fresh labeled data is required for a fair comparison. Equal scores retain Champion. The static dataset demonstrates orchestration, not adaptation.

The Dev bundle resolves the current live endpoint version before deployment to avoid resetting it to version 9. This assumes the existing endpoint is present; a fresh workspace requires explicit bootstrap. Keep scheduled training paused during bundle deployments; GitHub concurrency alone does not serialize Databricks schedules. Do not enable the schedule until this operational coordination is established. Endpoint updates use the SDK and preserve the existing entity settings; verify AI Gateway and traffic configuration after deployment. If endpoint update or smoke test fails, inspect endpoint and restore the previous version if needed; automatic rollback is not implemented. Champion is updated only after smoke test succeeds.

CI uses a placeholder version for validation only, not deployment. Monitoring resources remain in place and are not migrated in this PR. Production promotion still resolves the live Champion alias; pin an approved release version before enabling unattended CT in a production release process.

## AI Gateway preservation

Dev CI and deployment read the live endpoint and supply its current model version and AI Gateway configuration through target-specific bundle variable overrides. The endpoint remains bundle-managed. Missing gateway configuration blocks deployment rather than disabling logging. This preserves existing settings rather than inventing telemetry table names; live API compatibility and telemetry continuity must be checked after deployment. CI now requires read access to the existing Dev endpoint.

## Daily schedule activation

The desired bundle schedule is UNPAUSED at 02:00 Asia/Kolkata. Deployment pauses the existing job, drains active runs, resolves live serving settings, deploys with a PAUSED override, runs CT, then enables the schedule only on success. A failed deployment leaves the schedule paused; rerun the deployment after resolving the issue. Do not manually launch legacy or training jobs during deployment. This is operational coordination, not an atomic distributed lock; an in-flight trigger or manual launch can still race. The final schedule update uses the Jobs API to avoid a second bundle deployment resetting serving settings. The existing endpoint and job are prerequisites. Verify CLI syntax and live behavior before relying on unattended runs.
