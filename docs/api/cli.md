# CLI

Command-line interface for vlbipy: one subcommand per pipeline stage, each a
thin translation of flags into `VLBIObs` namespace calls. Supports a TOML
config file, CLI parameter overrides, or a combination.

## Usage

```bash
# Full pipeline (config file, CLI parameters, or both)
vlbipy pipeline -p rsm07 -t 3C395 --phasecal J1848+3219 --fringe-finder 3C345
vlbipy pipeline -p rsm07 --config my_project.toml

# vlbipy -p ... (no subcommand) is shorthand for `vlbipy pipeline -p ...`
vlbipy -p rsm07 -t 3C395 --phasecal J1848+3219 --fringe-finder 3C345

# One stage at a time
vlbipy import -p rsm07 -t 3C395 --phasecal J1848+3219 --fringe-finder 3C345
vlbipy calibrate bandpass fringefit -p rsm07       # selected steps, in order given
vlbipy flag aoflagger -p rsm07
vlbipy plot caltables uv_coverage -p rsm07
vlbipy selfcal -p rsm07
vlbipy image -p rsm07
vlbipy export -p rsm07                             # UVFITS of every source

# Summary only
vlbipy summary -p rsm07

# Installed version (the one written in pyproject.toml)
vlbipy --version

# Control what re-runs
vlbipy pipeline -p rsm07 --list-steps           # the steps, and which ones are done
vlbipy pipeline -p rsm07 --from-step bandpass   # redo that step and everything after
vlbipy pipeline -p rsm07 --to-step apply        # stop once that step is done
vlbipy pipeline -p rsm07 --scratch              # forget all progress and start over

# The help: the commands; a command's usual options; all of them
vlbipy -h
vlbipy pipeline -h
vlbipy pipeline --help-all

# Skip the dispersive (ionospheric) delay in the fringe fit
vlbipy pipeline -p rsm07 -t 3C395 --no-ionos
```

See [CLI usage](../usage/cli.md) for the full walkthrough.

## API Reference

::: vlbipy.cli
