# LongWhisper

```text
    __                     _       ____    _
   / /   ____  ____  ____ | |     / / /_  (_)________  ___  _____
  / /   / __ \/ __ \/ __ `/ | /| / / __ \/ / ___/ __ \/ _ \/ ___/
 / /___/ /_/ / / / / /_/ /| |/ |/ / / / / (__  ) /_/ /  __/ /
/_____/\____/_/ /_/\__, / |__/|__/_/ /_/_/____/ .___/\___/_/
                  /____/                     /_/
```

Turn audio of any length into text, with [OpenAI's Whisper](https://platform.openai.com/docs/guides/speech-to-text).
Works on Windows, macOS and Linux.

```sh
longwhisper configure              # only once, saves your OpenAI key
longwhisper talk.mp3 -o talk.txt   # turns the audio into text
```

OpenAI only accepts files up to 25 MB. LongWhisper cuts longer recordings at pauses in the speech,
transcribes the pieces at the same time and puts the text back together. You don't need to do anything.

**Good to know:** your audio is sent to OpenAI, which [charges per minute of audio](https://openai.com/api/pricing/).

## 1. Install

You need [Python](https://www.python.org/downloads/) 3.12 or newer, and [ffmpeg](https://ffmpeg.org), which reads the audio.

### Windows

1. Open the Start menu, type `PowerShell` and press Enter. Then run:
	```powershell
	winget install --id Python.Python.3.13 -e
	winget install --id Gyan.FFmpeg -e
	```
2. **Close PowerShell and open it again.** Then run:
	```powershell
	pip install longwhisper
	```

### macOS and Linux

1. Open a terminal and install ffmpeg:
	```sh
	brew install ffmpeg        # macOS, needs Homebrew: https://brew.sh
	sudo apt install ffmpeg    # Ubuntu and Debian
	```
2. Install LongWhisper:
	```sh
	pip install longwhisper
	```

If you see `externally-managed-environment`, install [pipx](https://pipx.pypa.io) and run `pipx install longwhisper` instead.

To update it later, run `pip install --upgrade longwhisper` (or `pipx upgrade longwhisper`).

### Latest version from Git

To get changes that were not released yet. It needs [Git](https://git-scm.com/downloads):

```sh
pip install "git+https://github.com/antunesleo/longwhisper.git"
```

## 2. Add your OpenAI key

The key is like a password that lets LongWhisper use your OpenAI account.

1. Create one at <https://platform.openai.com/api-keys>. Your account needs credit or a payment method.
2. Run this and paste the key:
	```sh
	longwhisper configure
	```

**Nothing shows up while you paste, that is normal.** On Windows, if Ctrl+V does not work, right-click to paste.
To change the key later, run the same command again.

## 3. Transcribe

```sh
longwhisper talk.mp3 -o talk.txt
```

The text is saved in `talk.txt`. Without `-o`, it is shown on the screen.

If the file is in another folder, write its full path. Use quotes if it has spaces:

```sh
longwhisper "C:\Users\Maria\Music\my talk.mp3" -o "C:\Users\Maria\Documents\my talk.txt"
```

On Windows, right-click the file (Shift + right-click on Windows 10) and choose "Copy as path" to get it ready to paste.

It works with mp3, m4a, wav, ogg, mp4 and almost any other audio or video file.

## Common needs

| I want to... | Add this |
| --- | --- |
| Tell the language, for better results | `--language pt` |
| Get names and difficult words right | `--prompt "Ada Lovelace, Kubernetes"` |
| Go faster | `--workers 10` |
| Know when each sentence was said | `--format json` |

You can combine them:

```sh
longwhisper talk.mp3 --language pt --workers 10 -o talk.txt
```

## All the options

`longwhisper help` shows this list too.

| Option | What it does |
| --- | --- |
| `-o`, `--output` | File to save the result to |
| `-f`, `--format` | `text` (default) or `json`, which has [more details](#json-output) |
| `-w`, `--workers` | How many pieces to transcribe at the same time. Default: 4 |
| `--language` | Language of the audio, like `en` or `pt`. Default: detected automatically |
| `--prompt` | Names and words that help Whisper understand the audio |
| `--temperature` | From 0 to 1. Higher values make the result more random |
| `--chunk-minutes` | How long each piece is, from 1 to 45 minutes. Default: calculated for you |
| `--whisper` | Set [anything else in the Whisper API](#any-whisper-setting) |
| `-q`, `--quiet` | Hide the progress |

## Advanced

### Any Whisper setting

**Any parameter of the [Whisper API](https://platform.openai.com/docs/api-reference/audio/createTranscription)
can be set with `--whisper NAME=VALUE`.** It is sent to OpenAI as it is. Repeat it to set more than one:

```sh
longwhisper talk.mp3 --whisper temperature=0.2 --whisper language=pt
```

For lists, add `[]` to the name. This gives the time of each word:

```sh
longwhisper talk.mp3 -f json --whisper "timestamp_granularities[]=word" --whisper "timestamp_granularities[]=segment"
```

- Only OpenAI checks the names and values, so mind the typos
- `file`, `response_format` and `stream` can't be set, LongWhisper needs them to join the pieces
- `model` must support the `verbose_json` format, like `whisper-1`, the default

### JSON output

`--format json` gives everything Whisper answers. Times are in seconds from the start of your recording:

```json
{
  "text": "Good morning everyone. Today we are...",
  "language": "english",
  "duration": 3837.18,
  "segments": [{ "id": 0, "start": 0.0, "end": 2.4, "text": " Good morning everyone.", "...": "..." }]
}
```

### Key in an environment variable

Set `LW_OPENAI_API_KEY` to use a key without saving it. It wins over the one saved by `longwhisper configure`,
which is in `.longwhisper/.env` in your home folder, as plain text. `OPENAI_API_KEY` and the `.env` files of
your projects are ignored.

### Use it from Python

```python
from longwhisper import transcribe

result = transcribe("talk.mp3", language="en", workers=10, whisper={"temperature": 0.2})

print(result.text)
for segment in result.segments:
    print(segment["start"], segment["end"], segment["text"])
```

`result` also has `language`, `duration`, `words` (if asked for) and `to_dict()`. Pass `client=` to use your own
OpenAI client, and `on_progress=` to follow the progress (it may be called from other threads).

### Work on the code

It needs [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/antunesleo/longwhisper.git
cd longwhisper
uv sync
uv run pre-commit install            # only once, checks the code before each commit
uv run pytest                        # needs ffmpeg, but not an OpenAI key
uv run pre-commit run --all-files    # ruff and ty, without committing
```

If ruff fixes something while you commit, the commit stops. Run `git add` on the changes and commit again.

To release a new version to PyPI, commit the new version number first. `make publish` builds it and asks for your PyPI token:

```sh
uv version --bump patch
git commit -am "release $(uv version --short)"
make publish
```

## License

[MIT](https://github.com/antunesleo/longwhisper/blob/main/LICENSE)
