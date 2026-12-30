# 0007. Read-only mapped storage for weights

## Context

Model weights can be much larger than the temporary activation arena. Loading a
whole checkpoint into a heap buffer would require a separate copy of its data.

## Decision

On macOS and Linux, `MappedFile` opens a regular file, checks its size on the
open descriptor, and maps the entire nonempty file with `PROT_READ` and
`MAP_PRIVATE`. The descriptor closes after mapping. The owner releases the
mapping on destruction. Setup errors throw `std::system_error`.

Consumers validate offsets before slicing the read-only byte span and creating
a `ConstTensorView`. The mapping layer has no knowledge of checkpoint formats.

## Consequences

The OS can page in weights on demand. The owner must outlive all views. Private
mapping does not guarantee a snapshot. Keep the underlying file unchanged,
since truncating it can cause a fault on later access.

The unit test checks pointer identity and bytes at a nonzero offset in the
checked-in FP32 fixture. It runs without downloading a model.
