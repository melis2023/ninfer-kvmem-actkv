"""Output options shared by the conversion and repacking commands."""

from argparse import ArgumentParser

from .writer import DEFAULT_VERSION


def add_artifact_version(parser: ArgumentParser, flag: str = "--artifact-version") -> None:
    parser.add_argument(
        flag,
        type=int,
        choices=(3, 4),
        default=DEFAULT_VERSION,
        help="Write a v%(default)s package by default. Select v3 for older engines.",
    )
