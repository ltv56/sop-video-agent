"""Prints the last lines of the background run's log. The last line is `EXIT <code>` when done."""

lines = open("/content/run.log").read().splitlines()
print("\n".join(lines[-3:]), flush=True)
