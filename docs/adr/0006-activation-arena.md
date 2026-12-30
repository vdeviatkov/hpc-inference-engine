# 0006. Fixed-capacity arena for temporary tensors

## Context

Tensor views borrow their backing storage. During inference, allocating a new
activation must preserve earlier views and avoid heap traffic in the hot path.

## Decision

Allocate one 64-byte-aligned buffer at construction. Advance a byte offset for
each request, padding the start to a 64-byte boundary. Check against remaining
capacity before adding offsets so even a maximal request cannot wrap around.
Return an empty span on failure and leave the offset unchanged.

## Consequences

The caller sizes the arena up front and coordinates access. Padding costs up to
63 bytes between allocations. Individual allocations cannot be freed. Reset
reclaims the entire buffer without clearing it and invalidates every borrowed
view. Callers must finish using all temporaries before resetting the arena.
