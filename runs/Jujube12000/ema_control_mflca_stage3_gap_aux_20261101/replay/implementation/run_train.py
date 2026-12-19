"""Run the original trainer with this isolated model/loss and logging bindings."""
import sys
sys.dont_write_bytecode = True

from adapter import load_upstream_entrypoint

if __name__ == "__main__":
    load_upstream_entrypoint("train").main()
