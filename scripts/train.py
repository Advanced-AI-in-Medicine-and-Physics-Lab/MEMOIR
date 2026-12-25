#!/usr/bin/env python3
from memoir.cli import build_train_parser, train_main


def main() -> int:
    return train_main()


if __name__ == "__main__":
    raise SystemExit(main())
