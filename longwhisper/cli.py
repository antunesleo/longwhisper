import argparse
import getpass
import io
import json
import logging
import sys
from typing import Any, NoReturn

from openai import OpenAIError
from pydub.exceptions import PydubException

from longwhisper.config import save_openai_api_key
from longwhisper.terminal import Terminal
from longwhisper.transcription import DEFAULT_WORKERS, transcribe


FORMATS = ("text", "json")
LIST_PARAM_SUFFIX = "[]"

USAGE = """longwhisper AUDIO [options]
       longwhisper configure
       longwhisper help"""

HELP_EPILOG = """commands:
  configure             ask for your OpenAI API key and save it for the next runs
  help                  show this help message

examples:
  longwhisper configure
  longwhisper talk.mp3
  longwhisper talk.mp3 --language pt -o talk.txt
  longwhisper talk.mp3 --format json --whisper temperature=0.2 -o talk.json
"""


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    terminal = Terminal()

    if argv[:1] == ["help"]:
        argv = [*argv[1:], "--help"]
    if argv[:1] == ["configure"]:
        _build_configure_parser(terminal).parse_args(argv[1:])
        terminal.banner()
        return _configure(terminal)

    parser = _build_parser(terminal)
    args = parser.parse_args(argv)

    _use_utf8_if_stdout_is_redirected()

    if args.audio is None:
        parser.error("the path to the audio file is required, see `longwhisper help`")

    if args.quiet:
        terminal.live = False
    terminal.banner()

    _log_to_stderr(show_progress=not args.quiet and not terminal.live)

    try:
        terminal.show_audio_file(args.audio)
        transcription = transcribe(
            args.audio,
            workers=args.workers,
            chunk_minutes=args.chunk_minutes,
            language=args.language,
            prompt=args.prompt,
            temperature=args.temperature,
            whisper=_join_whisper_params(args.whisper),
            on_progress=terminal.show_progress,
        )
        terminal.ensure_stopped(succeeded=True)
    except (OpenAIError, PydubException, OSError, RuntimeError, ValueError) as error:
        terminal.ensure_stopped(succeeded=False)
        terminal.error(error)
        return 1
    except KeyboardInterrupt:
        terminal.ensure_stopped(succeeded=False)
        terminal.cancelled("cancelled")
        return 130
    finally:
        terminal.ensure_stopped(succeeded=False)

    if args.format == "json":
        output = json.dumps(transcription.to_dict(), ensure_ascii=False, indent=2)
    else:
        output = transcription.text

    if args.output:
        try:
            with open(args.output, "w", encoding="utf-8") as output_file:
                output_file.write(output + "\n")
            terminal.summary(transcription, args.output)
            return 0
        except OSError as error:
            terminal.error(error)
            print(output)
            return 1

    terminal.summary(transcription, None)
    if sys.stdout.isatty():
        terminal.transcript_header()
    print(output)
    return 0


def _use_utf8_if_stdout_is_redirected() -> None:
    if isinstance(sys.stdout, io.TextIOWrapper) and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")


def _log_to_stderr(show_progress: bool) -> None:
    logging.basicConfig(level=logging.WARNING, format="%(message)s", stream=sys.stderr)
    logging.getLogger("longwhisper").setLevel(logging.INFO if show_progress else logging.WARNING)


def _configure(terminal: Terminal) -> int:
    try:
        api_key = getpass.getpass("OpenAI API key (it is not shown while you type or paste): ")
        path = save_openai_api_key(api_key)
    except (EOFError, KeyboardInterrupt):
        terminal.cancelled("cancelled, nothing was saved")
        return 1
    except (OSError, ValueError) as error:
        terminal.error(error)
        return 1
    terminal.success(f"API key saved to {path}")
    return 0


def _parse_whisper_param(argument: str) -> tuple[str, str]:
    name, separator, value = argument.partition("=")
    if not separator or not name.removesuffix(LIST_PARAM_SUFFIX):
        raise argparse.ArgumentTypeError(f"{argument!r} is not in the form NAME=VALUE")
    return name, value


def _join_whisper_params(params: list[tuple[str, str]]) -> dict[str, str | list[str]]:
    joined: dict[str, str | list[str]] = {}
    lists: dict[str, list[str]] = {}
    for name, value in params:
        if name.endswith(LIST_PARAM_SUFFIX):
            name = name.removesuffix(LIST_PARAM_SUFFIX)
            joined[name] = lists.setdefault(name, [])
            lists[name].append(value)
        else:
            joined[name] = value
    return joined


class _ParserWithBanner(argparse.ArgumentParser):
    def __init__(self, terminal: Terminal, **options):
        super().__init__(**options)
        self._terminal = terminal

    def print_help(self, file: Any = None) -> None:
        self._terminal.banner()
        super().print_help(file)

    def error(self, message: str) -> NoReturn:
        self._terminal.banner()
        super().error(message)


def _build_parser(terminal: Terminal) -> argparse.ArgumentParser:
    parser = _ParserWithBanner(
        terminal,
        prog="longwhisper",
        usage=USAGE,
        description="Transcribe audio of any length with the OpenAI Whisper API.",
        epilog=HELP_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("audio", nargs="?", help="path to the audio file")
    parser.add_argument("-o", "--output", help="write the transcript to this file instead of stdout")
    parser.add_argument(
        "-f",
        "--format",
        choices=FORMATS,
        default="text",
        help="text, or json with the language, duration and timed segments (default: %(default)s)",
    )
    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="how many chunks to transcribe in parallel (default: %(default)s)",
    )
    parser.add_argument(
        "--chunk-minutes",
        type=float,
        help="target duration of each chunk (default: calculated from the size of the file)",
    )
    parser.add_argument("--language", help="language of the audio, e.g. en (default: auto-detect)")
    parser.add_argument("--prompt", help="text to guide the transcription, e.g. names and jargon")
    parser.add_argument("--temperature", type=float, help="sampling temperature, from 0 to 1")
    parser.add_argument(
        "--whisper",
        action="append",
        type=_parse_whisper_param,
        default=[],
        metavar="NAME=VALUE",
        help="set any parameter of the Whisper API, e.g. temperature=0.2. Can be repeated",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="do not show progress")
    return parser


def _build_configure_parser(terminal: Terminal) -> argparse.ArgumentParser:
    return _ParserWithBanner(
        terminal,
        prog="longwhisper configure",
        description="Ask for your OpenAI API key and save it for the next runs.",
    )
