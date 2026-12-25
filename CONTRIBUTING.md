# Contributing

Bug reports and pull requests are welcome. For a larger change, please open an issue first.

- **Where code comes from.** Engine code in this project is original. Please read the [source policy](Documentation/Development.md#source-policy) before you write any, and don't port code from other Metal, MLX or Core ML implementations.
- **Tests.** Run `swift test`, and `uv run --group validation pytest` in `Tools/`. GitHub's machines have no GPU with Metal 4, so run the tests on a Mac that does. If you change an engine, convert at least one model first, because the comparison with the official implementation is skipped without it.
- **Speed.** If you change a kernel, include `bhmetal benchmark model` results from before and after, with the chip and macOS version.
- **Reports.** Please add your chip, your macOS version, and the output of `bhmetal info`.

By contributing you agree that your work is published under the [MIT License](LICENSE).
