# Monitoring as Code — discovery

Run **Discover Dev Monitoring Configuration** manually after merging this PR. It performs only read operations against the existing Dev workspace using the existing GitHub secrets. It does not deploy a bundle, run training, refresh a monitor, or create/update/delete resources.

The workflow intentionally emits a limited configuration summary, not raw API responses, because this repository is public. Do not paste credentials, recipient addresses or raw workspace exports into GitHub. If discovery fails, inspect the API generation and permissions; do not create a replacement resource.

Next phase: confirm existing resource identity and bundle binding support for the installed CLI, then adopt existing resources with an explicit no-create/no-delete plan review. Existing AI Gateway preservation remains unchanged. The monitor assets directory and alert recipient details must be supplied securely if needed. The quality-monitors read command is deprecated but used here for the existing inference profiling configuration; assess migration to data-quality before managing it. No production changes.
