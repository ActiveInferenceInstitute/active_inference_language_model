# Troubleshooting

The [troubleshooting guide](guides/troubleshooting.md) covers installation,
runtime and release checks.

## CUDA

For the `requires_cuda12` pytest marker, see the
[JAX pins, CUDA plugin and device check](guides/troubleshooting.md#jax-version-changes-float-results-or-breaks-pymdp).

The marker in the [package configuration](../pyproject.toml) records this
path. The connected GUM reader authenticates that configuration against the
measurement source and permits changes only to project URLs. Keeping the
original path lets the guide move without changing that input. The report,
its other execution inputs and the release checks remain independently
required.
