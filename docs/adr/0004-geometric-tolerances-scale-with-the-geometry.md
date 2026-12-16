# Geometric tolerances scale with the geometry

Status: accepted; the existing code does not follow it everywhere yet.

A tolerance that decides whether geometry is degenerate, collapsed, coincident
or parallel is a dimensionless factor times a length (or area) taken from the
geometry being compared: its extent, a ring radius, a segment length. The same
object at any world scale gets the same decision. A world-unit floor such as
`max(1.0, scale) * factor`, or a bare absolute `_EPSILON` compared with a length,
behaves like a fixed error floor below unit scale and is not equivalent.

An absolute epsilon is right only for quantities whose scale is fixed by
construction: unit vectors, cosines, weights and normalized parameters in
[0, 1]. Name such a constant for what it compares.

When changing a tolerance in a guide or solver, exercise the same geometry
at unit and tiny scale in the [geometry probes](../../tests/warp/).
