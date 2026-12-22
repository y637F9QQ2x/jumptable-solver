# Jump Table Solver

Resolves the switch jump tables that Binary Ninja leaves unresolved or cuts
short. You describe a table once as a switch idiom (table address, entry count
and size, signedness, shift, base, first case value, default target, value
table, strided elements or instruction slots), or the plugin extends a table
that Binary Ninja stopped at a data variable inside it (experimental). Every
target is decoded and validated, previewed when `confirmApply` is on and
Binary Ninja runs with a UI, then applied in one undo step: user indirect
branches on every function that contains the jump, a typed and named table,
case comments and a tag on the jump.

All commands are in the `Plugins > Jump Table Solver` menu; the settings are
under `Settings > Jump Table Solver` (keys `jumptable_solver.*`); log messages
come from the `Jump Table Solver` logger.

## Features

- **Switch idioms.** One idiom covers the table shapes compilers and
  protectors emit: absolute pointers (any width, ARM pointers with bit 0 set
  for Thumb code), offsets from the table, from an explicit base (an `adr`
  label, the image base for MSVC RVAs) or from the PC (ARM +8, Thumb +4),
  added or subtracted, sign- or zero-extended and shifted left (AArch64 byte
  and halfword tables, Thumb-2 `tbb`/`tbh`), big- or little-endian, a
  separate value table that maps case values to entries (MSVC byte index
  tables), strided elements with the target at a field offset (VM handler
  tables) and elements that are instructions (runs of `b` or `jmp` slots).
- **Pre-filled dialog.** Specify Switch Idiom reads Binary Ninja's own
  value-set bound of the jump table load (the guard on the index; its lowest
  value becomes the case value of entry 0) and suggests a shape whose every
  entry decodes to code. When only an MSVC value table has a bound, the dialog is pre-filled
  with that value table. The suggestion is never applied without you: you
  confirm or change it in the dialog, and with `confirmApply` on (the
  default) and a UI, the preview shows every case, target and check before
  anything is applied. The dialog also takes an idiom text (such as one the
  report suggests), which is used instead of the fields when not empty. An
  answer that is not a valid idiom is reported and the dialog opens again
  with that answer (up to 16 times; Cancel leaves).
- **Truncated tables (experimental).** Binary Ninja ends a table at a data
  variable that starts inside it (binaryninja-api issues #8672 and #4528).
  Repair Truncated Tables finds resolved jumps whose bound gives more entries
  than Binary Ninja resolved, confirms the table shape by reproducing Binary
  Ninja's own targets from the leading entries, validates the new targets and
  extends the table. Of the value ranges along the index (its definition may
  carry a wider one, such as 0 to 255 for a byte), the narrowest one is the
  bound. A bound with no table shape that reproduces Binary Ninja's targets,
  with several shapes that disagree on the new entries, or with a data
  variable inside it that is an object of its own (an array such as the next
  jump table, or an address code refers to) is rejected with the reason. The
  preview lists every new target, its warnings and the data variables inside
  each table.
- **Validation.** A target must be mapped, executable, in a code section and
  decode as an instruction (Binary Ninja's section semantics and
  disassembler), aligned for the architecture (Thumb targets to 2 bytes) and
  outside the table bytes, and must not be the start of another function.
  Targets far from the function (cold sections), in writable memory, inside
  an instruction of a basic block Binary Ninja already has, or at the start
  of a function Binary Ninja created on its own near the jump that nothing
  else calls (a case block a linear sweep split off) only get a warning; a
  repair or a suggestion also refuses a target inside an instruction. By
  default one failing target or unreadable entry blocks the whole idiom.
- **Report.** Show Report (No Changes) lists the jumps this plugin solved
  (checked again against the view), the tables that can be repaired, the
  rejected ones with the reason, and the jumps Binary Ninja could not resolve
  with hints: Binary Ninja's bound, a suggested idiom text, and pointers to the
  built-in settings for tables in writable memory and for large tables.
  A scan checks at most 100,000 indirect jumps; past that the report says
  so and its counts are lower bounds ("at least").
- **Non-destructive.** Binary Ninja's own targets are always kept in the
  branch list, existing user symbols and user types are kept (a user array is
  only lengthened when its element type matches, and a table with a user data
  variable inside it is left untyped), only automatically discovered data
  variables inside a confirmed table are removed (and only when tables are
  typed), and only this plugin's own comment lines are replaced. Applying the
  same idiom again changes nothing.

### The idiom text

The idiom has a one-line text form that the dialog's answers are stored as,
that reports show and that the scripting functions accept:

```
table=0x401000 count=32 size=4 signed kind=relative base=table shift=0 first=0 default=0x401200
```

| Key or flag | Meaning |
|---|---|
| `table=` | Address of the table (decimal or `0x` hexadecimal). |
| `count=` | Number of table entries (1 to `maxEntries`). |
| `size=` | Entry size in bytes: 1, 2, 4 or 8 (default 4). |
| `signed` / `unsigned` | Sign-extend the entries or not (default unsigned). |
| `kind=` | `absolute` (the entry is the target), `relative` (base plus entry) or `slot` (the element is an instruction; the target is `table + i * stride + offset`). |
| `base=` | For `relative`: `table`, `pc` (the jump address plus 8 on ARM, 4 on Thumb) or an address. |
| `shift=` | Shift the entries left by 0 to 8 bits before use. |
| `sub` | Subtract the entries from the base instead of adding them. |
| `stride=`, `offset=` | Element size and the entry's offset inside it, for tables of structures. |
| `first=` | Case value of entry 0, a signed 64-bit integer (may be negative). |
| `default=` | Default target, added to the branches with a `default` label. |
| `values=`, `vsize=`, `vcount=` | A value table: `vcount` entries of `vsize` (1, 2 or 4) bytes that give the jump entry of case `first + j`. |
| `tbb`, `tbh` | Thumb-2 presets: 1- or 2-byte unsigned offsets, shifted by 1, from the PC; the table defaults to the jump address plus 4. |

## Installation

Install it from the Extension Manager (`Plugins > Manage Extensions`) once it
is listed there, or copy (or clone) this repository into the Binary Ninja
user plugin directory (`Plugins > Open Plugin Folder...`) and restart Binary
Ninja. It needs Binary Ninja build 10601 or later with Python 3 and no other
packages.

## Usage

| Command | What it does |
|---|---|
| Plugins > Jump Table Solver > Specify Switch Idiom... | (also in the address context menu) Finds the indirect jump in the block at the cursor, asks for its idiom (pre-filled from the idiom applied earlier, else from Binary Ninja's bound and a suggested shape), then decodes, validates, previews and applies it. |
| Plugins > Jump Table Solver > Repair Truncated Tables... | (experimental) Finds the resolved tables Binary Ninja cut short, previews them with every new target and extends them all in one undo step. |
| Plugins > Jump Table Solver > Show Report (No Changes) | Lists solved, repairable, rejected and remaining jumps without changing the view. |

Notes:

- The site is the unresolved (or resolved) indirect jump in the cursor's
  basic block, or the cursor itself when it is on a jump. A jump that several
  functions share gets its branches in every one of them.
- Reading, decoding, validation and scanning run as background tasks with
  Cancel; one command runs per view at a time. Specify Switch Idiom reads the
  jump in the background, then shows the dialog. With a UI and
  `confirmApply` on, the preview is shown and a Yes/No question is asked
  before anything changes (pressing Cancel while the question is open
  applies nothing); headless runs, and runs with `confirmApply` off, apply
  directly and, with `showReport` on, show the preview in the report
  afterwards.
- Every apply is one undo step, and cancelling while the changes are written
  undoes them. Automatically discovered data variables removed inside a
  table are the exception: their removal is not a user action, so neither
  Undo nor a cancel brings them back (they stay removed and blacklisted).
- Binary Ninja updates its analysis in the background after an apply; until
  it is done, the report lists the jump as solved with the check `pending`.
- The applied idioms are stored in the view's metadata, keyed by the jump's
  offset from the start of the view, so they survive a rebase; the dialog is
  pre-filled with them the next time.
- Comment lines start with `[jumptable-solver]` and name the jump
  (`[jumptable-solver] case 1, 5 to 7 (switch at 0x401050)`); applying again
  replaces only those lines.

### Scripting

The commands' work is available synchronously from the Python console, without
a preview or a question. Binary Ninja loads the plugin under its folder name,
so take the module from `sys.modules`:

```python
import sys
plugin = next(m for n, m in sys.modules.items() if n.endswith("jumptable_solver.plugin"))

result = plugin.solve(bv, here, "tbb count=12", apply=False)  # decode and check only
print(result.markdown)                                        # the preview
result = plugin.solve(bv, here, "table=0x402000 count=8 size=4 signed kind=relative")
triage = plugin.triage(bv)                                    # what Show Report (No Changes) lists
repaired = plugin.repair(bv, apply=True)                      # Repair Truncated Tables without the question
```

`plugin.solve(bv, address, idiom_text, apply=True)` raises `ValueError` when
there is no jump at the address and for an invalid idiom; an idiom whose
targets fail validation is returned unapplied with the reason in
`result.solution.blocked`.

The applied idioms are stored as a JSON string (`format` is
`jumptable-solver-state`, `version` is `1`; treat anything else as absent):

```python
import json
state = json.loads(bv.query_metadata("jumptable_solver.state"))
state["sites"]  # {"x86_64@0x1050": {"idiom": "...", "origin": "manual", "targets": [...], "auto": [...]}}
```

## Settings

| Setting | Title | Default | Meaning |
|---|---|---|---|
| `jumptable_solver.maxEntries` | Maximum entries per table | 4096 | Largest table (entry count) an idiom or a repair may describe, 1 to 65536. |
| `jumptable_solver.typeTables` | Type tables | true | Define each solved table (and value table) as a typed, named array. |
| `jumptable_solver.caseComments` | Comment case targets | true | Comment every case target with its case values. |
| `jumptable_solver.tagSites` | Tag solved jumps | true | Add a `Jump Table Solver` tag with the idiom to each solved jump. |
| `jumptable_solver.allowPartial` | Apply valid targets only | false | Apply the targets that pass validation even when others fail; off refuses the whole idiom when any target fails or any entry cannot be read. |
| `jumptable_solver.confirmApply` | Preview before applying | true | Show the preview and ask before changing the view (only with a UI). |
| `jumptable_solver.showReport` | Show report | true | Show a Markdown report after a command. |

The plugin reads two built-in settings only to word the report's hints and
never changes them: `analysis.conservative.solveIndirectJumpTablesInWritableMemory`
(Binary Ninja solves tables in writable memory when it is on) and
`analysis.limits.maxLookupTableSize` (Binary Ninja's own table size limit,
4095 entries by default).

## Limitations

- The plugin works statically from the bytes in the view. Tables that are
  filled at run time, or computed jumps that are not table lookups, need an
  idiom whose entries are already in the view, or a dynamic tool.
- Binary Ninja already resolves common tables, and two built-in settings
  cover tables in writable memory and tables over 4095 entries; this plugin
  does not change them. It does not structure HLIL switches, and it does not
  apply a shape to an unresolved jump on its own: the dialog and the report
  only suggest one.
- Repair Truncated Tables is experimental: its reading of Binary Ninja's IL
  and value sets has been tested on synthetic IL, not yet measured on real
  binaries across compilers. Check the new targets in the preview. It needs
  Binary Ninja's own value-set bound for the jump table load and at least
  two resolved targets to confirm the shape; jumps without them are listed
  as unchecked. Tables larger than `maxEntries` or 4 MiB are left alone (not
  read). When only an inner load (an MSVC value table) has a bound, the jump
  is unchecked: the value table is never taken for the jump table.
- Telling the candidate table shapes of one jump apart reads at most 155,648
  table entries over all candidates (two full tables of 65536 entries plus
  256 entries per other candidate). A jump that needs more, such as a table
  crafted so that every shape decodes almost all of it, is rejected by Repair
  Truncated Tables and gets no suggested shape.
- A target that is the start of another function is rejected as a sign of a
  wrong shape, unless Binary Ninja created that function on its own, within
  64 KiB of the jump's functions, and no code outside the jump's functions refers to it
  (a case block a linear sweep split off): that only warns, and the function
  is left in place. Handler tables whose handlers are functions of their own
  cannot be applied through the plugin; their branches can still be set from
  the console with `Function.set_user_indirect_branches`.
- An idiom adds targets: Binary Ninja's own targets of the jump are always
  kept, so targets Binary Ninja resolved wrongly cannot be removed through
  the plugin (use `Function.set_user_indirect_branches` from the console).
- The applied idioms are stored in at most 8 MiB of metadata; beyond that the
  lists of applied targets are left out, and when even that is too much the
  record is not updated (the view's changes are still made, and a warning is
  logged).
- Strided tables and instruction slots are commented, not typed. Thumb
  targets of ARM code use the architecture Binary Ninja associates with the
  odd address.

## Prior art

Telling a disassembler how a switch is laid out is an established technique, and this plugin builds on what the
tools and write-ups below worked out and shared. It is a small, independent helper that brings part of that approach
to Binary Ninja users, and the projects below do much that it does not. Many thanks to their authors:

- IDA Pro's "Specify switch idiom" dialog and `switch_info_t` by Hex-Rays (commercial, built in) are explained in
  [Igor's tip of the week #53: Manual switch idioms](https://hex-rays.com/blog/igors-tip-of-the-week-53-manual-switch-idioms).
  The idiom fields here (table address, entry count and size, signedness, shift, base, subtraction, first case value,
  default target, separate value table, element-is-instruction tables) follow that design.
- Ghidra's `SwitchOverride.java` and `FixSwitchStatementsWithDecompiler.java` scripts by the National Security Agency
  (Apache License 2.0) override or recover switch targets in [Ghidra](https://github.com/NationalSecurityAgency/ghidra).
- [RecoverJumpTable](https://github.com/Narmjep/RecoverJumpTable) by Narmjep (MIT license) is a Ghidra script for
  jump tables.
- angr's `JumpTableResolver` (`angr/analyses/cfg/indirect_jump_resolvers/jumptable.py` in
  [angr](https://github.com/angr/angr), BSD 2-Clause license) resolves jump tables statically.
- [Jump table branch editor](https://github.com/Vasco-jofra/jump-table-branch-editor) by Vasco-jofra (MIT license,
  first released 2019) is a Binary Ninja dialog for editing the indirect branch targets of an instruction by hand.
- The `python/examples/jump_table.py` example in [binaryninja-api](https://github.com/Vector35/binaryninja-api) by
  Vector 35 (MIT license) sets the targets of a table of absolute code pointers. Vector 35's
  [User-Informed Data Flow](https://binary.ninja/2020/09/10/user-informed-dataflow.html) post describes the built-in
  ways to guide Binary Ninja's own analysis.
- [Binja Missing Link](https://github.com/FFRI/binja-missinglink) by Koh M. Nakagawa (FFRI Security, Apache License
  2.0) and [IndyResolve](https://github.com/klemmm/indyresolve) by klemmm (WTFPL) bring in the targets a program
  reached at run time, from LLDB and DynamoRIO traces. This plugin works statically from the bytes in the view, so the
  two approaches complement each other.
- [DispatchThis](https://github.com/YungBinary/DispatchThis) by YungBinary (MIT license per its README) and
  [bn-v850-jts](https://github.com/idaholab/bn-v850-jts) by Idaho National Laboratory (MIT license) resolve specific
  indirect-jump forms (flattened dispatchers, V850 tables) inside Binary Ninja.
- The article
  [Reversing complex jumptables in Binary Ninja](https://www.lodsb.com/reversing-complex-jumptables-in-binary-ninja)
  on lodsb.com walks through the strided handler table that the stride and field offset fields describe.

No code from these projects is used; this implementation follows the public Binary Ninja Python API documentation and
the published descriptions of the switch idioms above. This plugin is not affiliated with or endorsed by any of these
projects, their authors, Hex-Rays, the National Security Agency, FFRI Security, Idaho National Laboratory or
Vector 35.

## Development

The core in `jumptable_solver/core/` uses only the Python standard library.
The tests replace Binary Ninja with a stub of its Python API
(`tests/fake_binaryninja`), so no Binary Ninja installation is needed:

```
python -m pip install pytest "coverage[toml]"
python -m coverage run -m pytest tests/ -v
python -m coverage report
```

There is no bundled test data: `tests/tables.py` builds every table in memory
the way compilers lay it out (x86-64 GCC/Clang PIC rel32 and absolute
pointers, MSVC x64 RVAs with a byte index table, AArch64 byte and halfword
offsets, Thumb-2 `tbb`/`tbh`, ARM pointers to Thumb code, big-endian MIPS, a
strided VM handler table, ARM branch slots, a subtracting table and a
reproduction of binaryninja-api #8672), together with fake functions and SSA
IL. The parsers are fuzzed with fixed seeds. Tests that need something
outside the repository are skipped unless an environment variable turns them
on:

| Variable | Effect |
|---|---|
| `JUMPTABLE_SOLVER_SAMPLES` | A directory of raw memory dumps, each with a `<dump>.switches` file (one switch per line: `<arch> <dump base> <jump address> \| <idiom text> \| <expected targets>`): every idiom must decode to exactly the expected targets. |
| `JUMPTABLE_SOLVER_PERF` | Set to `1` to also assert the CPU-time budgets of the fuzz and scale tests (machine-dependent, so off by default; the tests' functional checks always run). |
| `BN_PYTHON_API` | Binary Ninja's `python` directory: the API conformance test compares the stub with its sources (the usual install locations are tried without it). |

## License

Third-party material and credits, with thanks:

- `.github/workflows/release.yml` is the release workflow of
  [Vector35/sample_plugin](https://github.com/Vector35/sample_plugin) (MIT license), copied
  unmodified as its header invites; its notice is in `.github/PROVENANCE.md`.
- The stand-in in `tests/fake_binaryninja/` was written for these tests and contains no code
  of Binary Ninja, but it repeats names, signatures and enumeration values of the Binary
  Ninja Python API ([Vector35/binaryninja-api](https://github.com/Vector35/binaryninja-api),
  MIT license, Copyright (c) 2015-2026 Vector 35 Inc); its notice is in
  `tests/fake_binaryninja/PROVENANCE.md`.

MIT, see [LICENSE](LICENSE).
