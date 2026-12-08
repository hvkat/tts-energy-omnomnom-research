from omnomnom.cli import main

if __name__ == "__main__":  # guard needed: multiprocessing "spawn" re-imports this module
    raise SystemExit(main())
