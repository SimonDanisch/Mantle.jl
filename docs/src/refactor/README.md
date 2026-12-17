# The Mantle refactor

This folder is the plan for Mantle's next API. **The API is not implemented yet**, only a
few cleanups from the ledger are. For Mantle as it works today, see the [README](https://github.com/SimonDanisch/Mantle.jl) and
the [examples](https://github.com/SimonDanisch/Mantle.jl/tree/main/Mantle/examples).

Read in this order:

1. [api-guide.md](api-guide.md): the whole API with short examples. Start here.
2. [recording-plan.md](recording-plan.md): the architecture, the rules and the order of work.
3. [examples.jl](examples.jl): longer use cases as pseudocode.
4. [example-simulation-to-video.md](example-simulation-to-video.md): one example across three
   packages, and what the plan is still missing for it.

To look things up:

| File | Contains |
|---|---|
| [api.md](api.md) | Every public call and type, and what a backend implements |
| [execution-contracts.md](execution-contracts.md) | How a run works in detail: loops, memory, sizes, kernel selection, ray queries, errors |
| [internals.jl](internals.jl) | Sketch of baking and recording |
| [resizing-and-raytracing.jl](resizing-and-raytracing.jl) | Sketch of growing arrays and acceleration structures |
| [refactor-ledger.md](refactor-ledger.md) | All work items with their status, and the decisions with their reasons |

If two files disagree, api.md decides about names and signatures, execution-contracts.md
about behavior and recording-plan.md about architecture.
