# Working on vectab

Build a small, reliable engine with shared semantics across language implementations, thin public adapters, and mechanical governance. Prefer fewer concepts and states over extra abstraction. Code and documentation are in English.

## Start with the task

| Task | Read |
|---|---|
| Behavior, safety, or memory guarantees | [Semantics](conformance/semantics.md), [engine reference](docs/design/engine.md), [validation](CONTRIBUTING.md#validation) |
| Performance-sensitive engine changes | [Engine reference](docs/design/engine.md) and [benchmarking](docs/development/benchmarking.md) |
| Mechanical boundaries or Core SLOC | [`policy.toml`](policy.toml), [review rules](.agentic-review.md) |
| Documentation, roadmap, or release | [Ownership table](docs/README.md#who-owns-what), [`ROADMAP.md`](ROADMAP.md), [`RELEASING.md`](RELEASING.md) |

## Development loop

Use the maintained Foundry CLI from the repository root (compact single-line JSON output for agents):

```sh
bun run --silent tools check
bun run --silent tools code HEAD
bun run --silent tools plan local
bun run --silent tools compare commit HEAD
bun run --silent tools compare peers --blocks 3
bun run --silent tools status --pr NUMBER
```

Keep raw benchmark outputs outside Git. Each language implementation follows its own language idioms inside `cpp/`, `rust/`, `go/`, or `python/` while sharing [`conformance/semantics.md`](conformance/semantics.md) and `conformance/vectors/`.
