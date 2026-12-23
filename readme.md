# Ollama Server Handler

A terminal chat for [Ollama](https://ollama.com) models that can also run commands on your Linux server, with your approval for anything that changes it.

- Replies stream as the model writes them.
- Ordinary chat is sent to the model with nothing added.
- Messages are saved to disk as the conversation goes.
- Everything is in one file, `model_handler.py`.

**This can be applied to any Ollama Models**

## Requirements

- Linux
- Python 3.8 or newer (no extra packages)
- A running Ollama server with at least one model

## Quick start

```bash
ollama pull qwen3:4b-instruct
python3 model_handler.py
```

Pick a model by number. If it has saved conversations, choose `n` for a new one or `e` to resume.

```
You> Read store.txt
You> Now replace its contents with "qwen was here"
```

The first runs on its own. The second shows you the command and waits for `y`.

## Chat commands

| Type | What it does |
|---|---|
| `/run <request>` | Allow commands for this message |
| `/tools on` | Allow commands for every message |
| `/tools off` | Turn off automatic command mode (`/run` still works) |
| `/tools auto` | Decide per message (default) |
| `/compact` | Summarize a long chat to free up context |
| `"""` | Start multi-line input; end with `"""` |
| `/exit`, `exit`, `quit`, Ctrl+D | Quit |
| Ctrl+C | Stop the current reply or command; at the prompt, quit |

## When the model can run commands

In `auto` mode, the handler turns commands on when your message looks like it is about the server: words such as *file*, *disk*, *service*, *read* or *edit*, a path, or a file name like `notes.txt`. It stays on for the next 3 messages, so follow-ups like "read that" work.

This is keyword matching, so it can miss. Use `/run` or `/tools on` when it does.

Models with Ollama's built-in tool calling use it, and you see `ready (built-in tool calling).` at startup. Other models reply with an `exec` code block that the handler runs.

## Permissions

Edit the two lists near the top of `model_handler.py`, then restart.

| List | Behavior |
|---|---|
| `AUTO_COMMANDS` | Runs without asking |
| `ASK_COMMANDS` | Runs only if you answer `y` |
| In neither | Refused |

One entry per line:

```
df                  # the command with any arguments
systemctl status    # only when it starts with these words
ip a $              # exactly this, nothing after it
```

Some `AUTO_COMMANDS` still ask first, for example:

- Writing to a file with `>` or `>>`
- `find -delete` or `-exec`, `sort -o`, `journalctl --rotate`
- Recursive `grep`
- Reading files that look secret, such as SSH keys, `/etc/shadow`, or names containing `password`, `token`, `secret` or `credential`

### What a command can contain

| Supported | Not supported |
|---|---|
| Pipes `\|` | `;`, `&&`, `\|\|` |
| `>` and `>>` at the end | `<`, `2>` |
| Quotes, `~`, wildcards | `$( )`, backticks, variable expansion |

Commands don't run through a shell, so `$HOME` is passed as plain text. They can't read your keyboard, so use flags such as `apt-get -y`. You also can't `cd`: use full paths.

## Settings

All optional, set as environment variables.

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_HOST` | `127.0.0.1:11434` | Ollama server address |
| `AI_NUM_CTX` | server's choice | Context window in tokens |
| `AI_KEEP_ALIVE` | `30m` | How long the model stays loaded |
| `AI_THINK` | model's choice | `on` or `off`, for thinking models |
| `AI_TOOLS` | `auto` | `auto`, `on` or `off` |
| `AI_MAX_STEPS` | `5` | Commands allowed per message |
| `AI_CMD_TIMEOUT` | `30` | Seconds allowed for auto-run commands |
| `AI_HISTORY_DIR` | `Model_History` beside the script | Where conversations are saved |

Approved commands get 15 minutes.

```bash
AI_NUM_CTX=16384 AI_TOOLS=on python3 model_handler.py
```

## Saved conversations

```
Model_History/
└── <model>/
    └── <date>-<time>-<first words>/
        ├── transcript.jsonl   # messages and command results
        └── session_log        # each command, the decision and exit code
```

These files are plain text and include command output, so treat them as sensitive. Folders from the older shell version, which hold only a `summary`, can still be resumed.

## Security

**The permission lists are a guardrail, not a sandbox.** They can't catch every way a command might expose data. A model can also be misled by text inside a file it reads, so check each approval prompt before answering `y`.

Approving `bash`, `python3`, `sudo` or `ssh` lets that command do anything those programs can.

Run the handler as a dedicated low-privilege user, not root:

```bash
sudo useradd -m -s /bin/bash aiagent
sudo install -d /opt/ai
sudo install -m 644 model_handler.py /opt/ai/
sudo -u aiagent -H env AI_HISTORY_DIR=/home/aiagent/history python3 /opt/ai/model_handler.py
```

That user may not be able to read your home folder. Put files you want the model to work on somewhere it can access.

## Troubleshooting

| Problem | Try |
|---|---|
| `cannot reach Ollama` | Check that Ollama is running: `systemctl status ollama` |
| Model says it can't access files | `/tools on`, or start the message with `/run` |
| `'x' is not in AUTO_COMMANDS or ASK_COMMANDS` | Add it to one of the lists |
| Model forgets earlier messages | `/compact`, or raise `AI_NUM_CTX` if you have the memory |
| Small model makes up results or misformats commands | Use a larger model |