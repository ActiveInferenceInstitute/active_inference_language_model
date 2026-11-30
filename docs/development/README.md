# Development and verification

| Task | Guide |
| --- | --- |
| Find a package or check an import boundary | [Code architecture](code-architecture.md) |
| Choose a comparator, threshold, and failure control | [Gate design](gate_design.md) |
| Determine what a passing check establishes | [Testing philosophy](testing_philosophy.md) |

The gate design defines `VACUOUS`, `UNREACHABLE`, `ABOVE_REFERENCE`, `UNAUDITED`,
`BRACKETED_BOUND`, and `BRACKETED_REFERENCE`. The hosted CI reference identifies
which arm checks each surface. [Hosted and local gates](../reference/hosted_ci.md)

[Contribution guide](../../CONTRIBUTING.md) · [Documentation hub](../README.md)
