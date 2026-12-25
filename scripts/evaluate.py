#!/usr/bin/env python3
from memoir.cli import (
    build_evaluate_parser,
    evaluate_main,
    parse_evaluate_args,
)

parse_eval_args = parse_evaluate_args


def main() -> int:
    return evaluate_main()


if __name__ == "__main__":
    raise SystemExit(main())
