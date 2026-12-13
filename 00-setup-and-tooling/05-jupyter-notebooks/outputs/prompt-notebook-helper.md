# Jupyter troubleshooting prompt

Use a minimal example with synthetic inputs. Remove server URLs, tokens, personal paths, environment dumps and private data from any shared output.

```text
Help isolate a Jupyter problem using the following observations.

Interface and kernel language =
Python and package versions =
Does the kernel use the intended virtual environment =
Smallest sequence of cells that reproduces the problem =
Expected result and actual result =
First failing cell after a kernel restart and a full run =
Sanitized error message =
Input shape, data type and approximate memory use =

Trace the variables read and written by each relevant cell.
Separate stale output, hidden state, missing imports and working directory issues.
If the kernel stopped, consider memory use and native package errors.
If the output looks wrong, check the data before changing display settings.
Suggest one minimal fix and a clean-kernel test that demonstrates it.
Do not request private files or authentication details.
```

## Quick checks

| Symptom | First check |
|---|---|
| Result changes after restart | Compare the order of assignment, computation and display. Recompute derived values together. |
| A deleted cell still seems to work | Restart and run the remaining cells in order. Restore the missing definition explicitly. |
| Import fails | Check `sys.executable` locally and compare it with the interpreter used for installation. |
| Chart or table missing | Run the imports, use the inline backend and leave the DataFrame as the final expression. |
| Memory keeps growing | Inspect array sizes and remaining references. Close unused figures. Restart if necessary. |
| Cell never finishes | Interrupt the kernel, inspect the loop or pending operation and reduce the input before retrying. |

[Return to the lesson](../README.md)
