"""Terminal chat handler for Ollama with guarded command execution.

Standard library only. Python 3.8+, Linux.

The commands the model may run are listed just below, under PERMISSIONS.

Environment (all optional):
  OLLAMA_HOST       server address               (default 127.0.0.1:11434)
  AI_NUM_CTX        context window in tokens     (default: server's choice)
  AI_KEEP_ALIVE     keep the model loaded for    (default 30m)
  AI_THINK          on | off                     (default: model's choice)
  AI_MAX_STEPS      commands per user message    (default 5)
  AI_CMD_TIMEOUT    seconds, auto-run commands   (default 30)
  AI_HISTORY_DIR    where conversations are kept (default ./Model_History)
  AI_TOOLS          auto | on | off              (default auto)
"""
import codecs
import glob
import json
import os
import re
import select
import shlex
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

try:
    import readline  # noqa: F401  (line editing and arrow keys for input())
    import termios
except ImportError:
    termios = None


AUTO_COMMANDS = """
# files and text
ls
cat
head
tail
grep
find
wc
stat
file
du
tree
diff
cmp
nl
od
strings
zcat
sort
uniq
cut
tr
echo
printf
pwd
basename
dirname
realpath
readlink
which
md5sum
sha256sum

# system information
whoami
id
groups
who
w
last
date
uptime
uname
hostname
nproc
free
df
vmstat
ps
lsof
lsblk
lscpu
lsmem
lsusb
lspci
sensors
dmesg
journalctl
getent passwd
getent group
getent hosts

# services, network, packages, models
systemctl status
systemctl is-active
systemctl is-enabled
systemctl is-failed
systemctl show
systemctl list-units
systemctl list-unit-files
systemctl list-timers
ss
ip a $
ip addr $
ip addr show
ip -br a $
ip link show
ip route $
ip route show
apt list
apt show
apt search
apt-cache policy
dpkg -l
dpkg -L
dpkg -s
pip list
pip3 list
docker ps
docker images
ollama list
ollama ps
nvidia-smi $
nvidia-smi -L
"""

ASK_COMMANDS = """
# files
rm
mv
cp
mkdir
rmdir
touch
ln
tee
install
truncate
chmod
chown
chgrp
sed
awk
tar
zip
unzip
gzip
gunzip
rsync
dd
mkfs
mkfs.ext4
mkfs.xfs
mount
umount

# services, users, system
systemctl
service
crontab
kill
pkill
killall
reboot
shutdown
poweroff
useradd
usermod
userdel
groupadd
groupdel
passwd
sudo
su
iptables
nft
ufw
firewall-cmd

# packages and programs
apt
apt-get
dpkg
snap
yum
dnf
pacman
pip
pip3
npm
npx
node
python
python3
perl
ruby
bash
sh
zsh
make
git
docker
podman
kubectl
ollama
nvidia-smi

# network
ip
ping
traceroute
dig
nslookup
curl
wget
ssh
scp
"""


def env_int(name, default):
    try:
        return int(os.environ.get(name, ""))
    except ValueError:
        return default


HISTORY_DIR = Path(os.environ.get("AI_HISTORY_DIR")
                   or Path(__file__).resolve().parent / "Model_History")
TOOLS = os.environ.get("AI_TOOLS", "auto").lower()
NUM_CTX = env_int("AI_NUM_CTX", 0)
KEEP_ALIVE = os.environ.get("AI_KEEP_ALIVE", "30m")
THINK = {"on": True, "off": False}.get(os.environ.get("AI_THINK", "").lower())
MAX_STEPS = env_int("AI_MAX_STEPS", 5)
CMD_TIMEOUT = env_int("AI_CMD_TIMEOUT", 30)
APPROVED_TIMEOUT = 900      # approved commands (package installs etc.) need longer
RESULT_LIMIT = 6000         # characters of command output given to the model

#Start up Tools
TOOL_NOTE = """(You are connected to this Linux server and can run commands on it, including reading and changing files. If this message needs that, do not say you lack access: reply with the command in a code block tagged exec, then stop and wait for the real output:
```exec
uptime
```
One command per block. Pipes work. To write a file use > or >>, for example: echo 'hello' > notes.txt
No ; && or $( ). Otherwise just answer as you normally would, in your usual friendly style.)

"""

NATIVE_NOTE = """(You are connected to this Linux server. If this message needs it, use run_command, including to read or change files; write files with > or >>. Do not say you lack access. Otherwise answer as you normally would, in your usual friendly style.)

"""

RUN_TOOL = {"type": "function", "function": {
    "name": "run_command",
    "description": "Run one Linux command on this server and get its output. Pipes, > and >> work; "
                   "; && and $( ) do not.",
    "parameters": {"type": "object", "required": ["command"], "properties": {
        "command": {"type": "string", "description": "The command line, e.g. ls -la /home"}}}}}

SERVER_TALK = re.compile(
    r"\b(server|linux|terminal|shell|commands?|execute|run (it|this|that)|"
    r"files?|folders?|director(y|ies)|disks?|storage|free space|memory|ram|cpu|gpu|"
    r"process(es)?|services?|daemon|systemd|logs?|uptime|ports?|ip address|network|"
    r"install(ed)?|packages?|docker|containers?|permissions?|kernel|hostname|"
    r"reboot|shut ?down|cron|running|nginx|apache|ssh|"
    r"read|open|edit|list|delete|create|save|write (to|in|into))\b"
    r"|(^|\s)(~|\.{0,2})/[\w.]|`|\w\.(txt|sh|py|log|conf|json|ya?ml|md)\b"
    r"|^\s*(run|ls|cat|df|du|ps|grep|systemctl|journalctl|whoami|pwd)\b",
    re.I)


TTY = sys.stdout.isatty()


def style(code, text):
    return f"\033[{code}m{text}\033[0m" if TTY else text


CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")


def clean(text):
    return CONTROL.sub("", text)


def emit(text):
    sys.stdout.write(text)
    sys.stdout.flush()


def base_url():
    host = os.environ.get("OLLAMA_HOST", "").strip() or "127.0.0.1:11434"
    if "://" not in host:
        host = "http://" + host
        if ":" not in host[7:]:
            host += ":11434"
    return host.replace("//0.0.0.0", "//127.0.0.1").rstrip("/")


URL = base_url()
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class OllamaError(Exception):
    pass


def request(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(URL + path, data, {"Content-Type": "application/json"})
    try:
        return OPENER.open(req, timeout=900)
    except urllib.error.HTTPError as e:
        raise OllamaError(f"{e.code}: {e.read().decode(errors='replace')[:500]}") from None
    except OSError as e:
        raise OllamaError(f"cannot reach Ollama at {URL} ({e})") from None


def api(path, body=None):
    with request(path, body) as resp:
        return json.load(resp)


def chat_body(model, messages):
    body = {"model": model, "messages": messages, "stream": True,
            "keep_alive": KEEP_ALIVE}
    if NUM_CTX:
        body["options"] = {"num_ctx": NUM_CTX}
    if THINK is not None:
        body["think"] = THINK
    return body


EXEC_BLOCK = re.compile(r"^[ \t]*```[ \t]*exec[ \t]*\r?\n(.*?)```", re.S | re.M)


class Reply:
    """One streamed reply. `text` stays valid even if streaming is interrupted."""

    def __init__(self):
        self.text = ""
        self.command = None    
        self.calls = []        
        self.stats = {}

    def stream(self, model, messages, show=True, tools=False, native=False):
        thinking = False
        body = chat_body(model, messages)
        if tools and native:
            body["tools"] = [RUN_TOOL]
        with request("/api/chat", body) as resp:
            try:
                for line in resp:         
                    obj = json.loads(line)
                    if obj.get("error"):
                        raise OllamaError(obj["error"])
                    msg = obj.get("message") or {}
                    if msg.get("thinking") and show:
                        thinking = True
                        emit(style("2", clean(msg["thinking"])))
                    self.calls.extend(msg.get("tool_calls") or [])
                    piece = msg.get("content") or ""
                    if piece:
                        if thinking:
                            emit("\n\n")
                            thinking = False
                        self.text += piece
                        if show:
                            emit(clean(piece))
                        if tools and "`" in piece:
                            found = EXEC_BLOCK.search(self.text)
                            if found:
                                self.command = found.group(1).strip()
                                self.text = self.text[:found.end()]
                                return self
                    if obj.get("done"):
                        self.stats = obj
                        return self
            except (OSError, ValueError) as e:
                raise OllamaError(f"stream broke: {e}") from None
        raise OllamaError("stream ended before the reply was complete")



READERS = set("cat grep head tail wc sort uniq cut md5sum sha256sum file date "
              "diff cmp nl od strings zcat".split())
SECRET = re.compile(
    r"^/etc/(g?shadow|sudoers|ssh/ssh_host)|^/root(/|$)|^/proc/[^/]+/environ$"
    r"|/\.(ssh|aws|gnupg|kube|docker|netrc|env)(\.|/|$)|/id_(rsa|ecdsa|ed25519)$"
    r"|\.(pem|key)$|(credential|password|secret|token)[^/]*$", re.I)


def entries(text):
    lines = (line.split("#")[0].split() for line in text.splitlines())
    return [words for words in lines if words]


RULES = {"auto": entries(AUTO_COMMANDS), "ask": entries(ASK_COMMANDS)}


def listed(argv, entries):
    for entry in entries:
        if entry[-1] == "$":
            if argv == entry[:-1]:
                return True
        elif argv[:len(entry)] == entry:
            return True
    return False


def parse(cmd):
    """Split a command into pipeline stages without ever using a shell.

    Returns (list of argv lists, redirect), redirect being None or (">" or ">>", path). ~ and wildcards expand only when unquoted.
    Raises ValueError for anything that would need a shell.
    """
    stages, argv = [], []
    word = pattern = ""
    started = wild = tilde = False
    quote = None
    operator, target_at = None, 0
    i = 0

    def finish():
        nonlocal word, pattern, started, wild, tilde
        if started:
            if tilde:
                word, pattern = os.path.expanduser(word), os.path.expanduser(pattern)
            matches = sorted(glob.glob(pattern)) if wild else []
            argv.extend(matches or [word])
        word = pattern = ""
        started = wild = tilde = False

    while i < len(cmd):
        c = cmd[i]
        literal = None
        if quote:
            if c == quote:
                quote = None
            elif c == "\\" and quote == '"' and cmd[i + 1:i + 2] in ('"', "\\"):
                i += 1
                literal = cmd[i]
            else:
                literal = c
        elif c in "'\"":
            quote, started = c, True
        elif c == "\\":
            if i + 1 >= len(cmd):
                raise ValueError("trailing backslash")
            i += 1
            literal = cmd[i]
        elif c.isspace():
            finish()
        elif c == ">":
            if operator or (started and word.isdigit()):
                raise ValueError("only one plain > or >> at the end is supported")
            finish()
            operator, target_at = ">", len(argv)
            if cmd[i + 1:i + 2] == ">":
                operator, i = ">>", i + 1
        elif c == "|":
            if operator:
                raise ValueError("> must come at the end")
            finish()
            if not argv:
                raise ValueError("empty pipeline stage (|| is not supported)")
            stages.append(argv)
            argv = []
        elif c in ";&<`" or cmd.startswith("$(", i):
            raise ValueError(";, &&, < and substitution are not supported")
        else:
            tilde = tilde or (c == "~" and not started)
            wild = wild or c in "*?["
            word += c
            pattern += c
            started = True
        if literal is not None:
            word += literal
            pattern += glob.escape(literal)
            started = True
        i += 1

    if quote:
        raise ValueError("unclosed quote")
    finish()
    redirect = None
    if operator:
        if len(argv) - target_at != 1:
            raise ValueError(f"{operator} needs exactly one file name")
        redirect = (operator, os.path.abspath(argv.pop()))
    if not argv:
        raise ValueError("empty command or pipeline stage")
    stages.append(argv)
    return stages, redirect


def long_opt(arg, *names):
    """GNU tools accept abbreviated long options, so match on prefixes."""
    head = arg.split("=", 1)[0]
    return head.startswith("--") and len(head) > 2 and any(n.startswith(head) for n in names)


def short_opt(arg, letters):
    return arg.startswith("-") and not arg.startswith("--") and any(x in arg[1:] for x in letters)


def touches_secret(args):
    for arg in args:
        if arg.startswith("-"):
            if "=" in arg:
                arg = arg.split("=", 1)[1]
            elif "/" in arg:
                arg = arg[arg.index("/"):]
            else:
                continue
        if SECRET.search(os.path.realpath(arg)) or SECRET.search(os.path.abspath(arg)):
            return True
        if os.path.isfile(arg):     # a private key can have any file name
            try:
                with open(arg, "rb") as f:
                    if b"PRIVATE KEY" in f.read(100):
                        return True
            except OSError:
                pass
    return False


def classify(argv):
    """Return 'auto', 'ask' or 'deny' for one pipeline stage."""
    name, args = argv[0], argv[1:]
    if "/" in name:
        return "deny"
    if not listed(argv, RULES["auto"]):
        return "ask" if listed(argv, RULES["ask"]) else "deny"

    risky = False
    if name in READERS:
        risky = touches_secret(args)
    if name == "grep":
        risky = risky or any(
            short_opt(a, "rR") or long_opt(a, "--recursive", "--dereference-recursive")
            or a.endswith("recurse") for a in args)
    elif name == "find":
        risky = any(a in ("-exec", "-execdir", "-ok", "-okdir", "-delete", "-fls",
                          "-fprint", "-fprint0", "-fprintf") for a in args)
    elif name == "sort":
        risky = risky or any(short_opt(a, "o") or long_opt(a, "--output", "--compress-program")
                             for a in args)
    elif name == "uniq":   # a second file name is an output file
        risky = risky or len([a for a in args if not a.startswith("-")]) > 1
    elif name == "file":
        risky = risky or any(short_opt(a, "C") or long_opt(a, "--compile") for a in args)
    elif name == "date":
        takes_value = {"-d", "-r", "-f", "--date", "--reference", "--file"}
        previous = ""
        for a in args:
            if (short_opt(a, "s") and not a.startswith("-I")) or long_opt(a, "--set"):
                risky = True
            elif not a.startswith(("-", "+")) and previous not in takes_value:
                risky = True  
            previous = a
    elif name == "ps":      
        risky = any(not a.startswith("-") and "e" in a and a.isalpha() for a in args)
    elif name == "hostname":
        risky = any(a not in ("-f", "-s", "-i", "-I", "-d") for a in args)
    elif name == "systemctl":
        risky = any(short_opt(a, "HM") or long_opt(a, "--host", "--machine") for a in args)
    elif name == "apt":
        risky = any(short_opt(a, "oc") or long_opt(a, "--option", "--config-file") for a in args)
    elif name == "ss":
        risky = any(short_opt(a, "KD") or long_opt(a, "--kill", "--diag") for a in args)
    elif name == "tree":
        risky = any(short_opt(a, "o") for a in args)
    elif name == "sensors":
        risky = any(short_opt(a, "s") or long_opt(a, "--set") for a in args)
    elif name == "dmesg":
        risky = any(short_opt(a, "cCnDE") or long_opt(a, "--clear", "--read-clear", "--console-off",
                    "--console-on", "--console-level") for a in args)
    elif name == "journalctl":
        risky = any(long_opt(a, "--vacuum-size", "--vacuum-time", "--vacuum-files", "--rotate",
                             "--flush", "--sync", "--relinquish-var", "--smart-relinquish-var",
                             "--setup-keys", "--update-catalog", "--cursor-file") for a in args)
    return "ask" if risky else "auto"


def run_pipeline(stages, timeout, redirect=None):
    """Run the stages, showing output live. Returns (exit_code, output, note)."""
    env = dict(os.environ, PAGER="cat", SYSTEMD_PAGER="cat", GIT_PAGER="cat")
    sink = None
    if redirect:
        try:
            sink = open(redirect[1], "ab" if redirect[0] == ">>" else "wb")
        except OSError as e:
            return 1, "", f"cannot write {redirect[1]}: {e.strerror}"
    read_fd, write_fd = os.pipe()
    procs = []
    head, tail, dropped = "", "", 0
    note = ""
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    try:
        try:
            stdin = subprocess.DEVNULL     
            for n, argv in enumerate(stages):
                last = n == len(stages) - 1
                proc = subprocess.Popen(
                    argv, stdin=stdin, stdout=(sink or write_fd) if last else subprocess.PIPE,
                    stderr=write_fd, env=env, start_new_session=True)
                if procs:
                    procs[-1].stdout.close()
                procs.append(proc)
                stdin = proc.stdout
        finally:
            os.close(write_fd)
            if sink:
                sink.close()

        deadline = time.monotonic() + timeout
        while True:
            if time.monotonic() > deadline:
                note = f"stopped after {timeout}s timeout"
                break
            if select.select([read_fd], [], [], 0.1)[0]:
                chunk = os.read(read_fd, 65536)
                if not chunk:
                    break
                text = clean(decoder.decode(chunk))
                emit(style("2", text))
                room = RESULT_LIMIT // 2 - len(head)
                head += text[:room]
                tail += text[room:]
                extra = len(tail) - RESULT_LIMIT // 2
                if extra > 0:
                    tail, dropped = tail[extra:], dropped + extra
            elif all(p.poll() is not None for p in procs):
                break
        if not note:
            for p in procs:
                p.wait(timeout=max(0.1, deadline - time.monotonic()))
    except KeyboardInterrupt:
        note = "interrupted by the user"
    except FileNotFoundError as e:
        note = f"command not found: {e.filename}"
    except (OSError, subprocess.TimeoutExpired) as e:
        note = str(e)
    finally:
        os.close(read_fd)
        for p in procs:
            if note or p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except OSError:
                    pass
            p.wait()

    middle = f"\n[... {dropped} characters omitted ...]\n" if dropped else ""
    code = procs[-1].returncode if procs else 127
    return code, head + middle + tail, note


def approve(stages, redirect):
    if not sys.stdin.isatty():
        return False
    if termios:    
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    shown = " | ".join(" ".join(shlex.quote(a) for a in argv) for argv in stages)
    if redirect:
        shown += f" {redirect[0]} {shlex.quote(redirect[1])}"
        if redirect[0] == ">" and os.path.isfile(redirect[1]):
            shown += f"\n  (replaces the current {os.path.getsize(redirect[1])} bytes)"
    print(style("1;33", "\n[NEEDS APPROVAL] this will run:") + f"\n  {shown}")
    try:
        return input("Approve? [y/N] ").strip().lower() == "y"
    except (EOFError, KeyboardInterrupt):
        print()
        return False


def command_of(call):
    try:
        args = call["function"]["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        return str(args["command"]).strip()
    except (KeyError, TypeError, ValueError):
        return ""


def execute(cmd, convo):
    """Apply the policy, run the command, log it. Returns (result_text, interrupted)."""
    decision, code, output, note, stages = "denied", 126, "", "", []
    try:
        if len(cmd) > 1000 or not cmd.isprintable():
            raise ValueError("command must be a single printable line under 1000 characters")
        stages, redirect = parse(cmd)
        verdicts = [classify(argv) for argv in stages]
        if "deny" in verdicts:
            refused = stages[verdicts.index("deny")][0]
            raise ValueError(f"'{refused}' is not in AUTO_COMMANDS or ASK_COMMANDS")
        if "ask" not in verdicts and not redirect:
            decision = "auto"
        elif approve(stages, redirect):
            decision = "approved"
        else:
            raise ValueError("the user did not approve it")
        print(style("36", f"\n$ {cmd}"))
        code, output, note = run_pipeline(
            stages, APPROVED_TIMEOUT if decision == "approved" else CMD_TIMEOUT, redirect)
        if output and not output.endswith("\n"):
            print()
        if redirect and code == 0 and not note:
            output += f"(output written to {redirect[1]})"
    except (ValueError, OSError) as e:
        note = f"not run: {e}"
    if note:
        print(style("33", f"\n[{note}]"))

    convo.log_command(cmd, decision, code, output[:2000])
    result = f"Command result for: {cmd}\nExit code: {code}\n"
    if note:
        result += f"Note: {note}\n"
    result += f"Output:\n{output or '(none)'}"
    return result, note == "interrupted by the user"


def append_line(path, record):
    data = (json.dumps(record) + "\n").encode()
    try:
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            while data:
                data = data[os.write(fd, data):]
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError as e:
        print(f"\nWARNING: could not save to {path}: {e}", file=sys.stderr)


def summary_seed(summary):
    return [{"role": "user", "content": "Summary of our earlier conversation, for context:\n\n" + summary},
            {"role": "assistant", "content": "Got it, I have the context."}]


class Conversation:
    def __init__(self, model_dir, path=None):
        self.model_dir = model_dir
        self.path = path           
        self.messages = []
        if path:
            self.load()

    def load(self):
        transcript = self.path / "transcript.jsonl"
        if not transcript.exists():
            summary = self.path / "summary"
            if summary.exists():
                for m in summary_seed(summary.read_text(errors="replace")):
                    self.add(m["role"], m["content"])
            return
        for line in transcript.read_text(errors="replace").splitlines():
            try:
                record = json.loads(line)
                if "compact" in record:
                    self.messages = summary_seed(record["compact"])
                else:
                    record.pop("ts", None)
                    record["role"], record["content"]  
                    self.messages.append(record)
            except (ValueError, KeyError, TypeError):
                continue         

    def ensure_dir(self, first_text):
        if self.path:
            return
        slug = re.sub(r"[^a-z0-9]+", "-", first_text.lower()).strip("-")[:40].strip("-")
        base = f"{datetime.now():%Y%m%d-%H%M%S}-{slug or 'conversation'}"
        for n in range(1, 1000):
            path = self.model_dir / (base if n == 1 else f"{base}-{n}")
            try:
                path.mkdir(mode=0o700)
                self.path = path
                return
            except FileExistsError:
                continue

    def add(self, role, content, **extra):
        self.ensure_dir(content)
        message = {"role": role, "content": content, **extra}
        self.messages.append(message)
        append_line(self.path / "transcript.jsonl",
                    {"ts": datetime.now().isoformat(timespec="seconds"), **message})

    def compact(self, summary):
        self.messages = summary_seed(summary)
        append_line(self.path / "transcript.jsonl", {"compact": summary})

    def log_command(self, command, decision, exit_code, output):
        append_line(self.path / "session_log",
                    {"ts": datetime.now().isoformat(timespec="seconds"), "command": command,
                     "decision": decision, "exit_code": exit_code, "output": output})



def pick(title, items):
    print(f"\n{title}")
    for n, item in enumerate(items, 1):
        print(f"  {n}) {item}")
    while True:
        choice = input("Number: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(items):
            return items[int(choice) - 1]
        print("Invalid selection.")


def choose_conversation(model):
    name = re.sub(r"[/\s]+", "_", model).replace("..", "_")  
    model_dir = HISTORY_DIR / name
    model_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    saved = sorted((p for p in model_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
                    and ((p / "transcript.jsonl").exists() or (p / "summary").exists())),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    if saved and input("New conversation or existing? [n/e] ").strip().lower() == "e":
        chosen = pick("Saved conversations (newest first):", [p.name for p in saved])
        return Conversation(model_dir, model_dir / chosen)
    return Conversation(model_dir)


def read_message():
    line = input("\nYou> ")
    if not line.startswith('"""'):
        return line.strip()
    lines = [line[3:]]
    while not lines[-1].endswith('"""'):
        lines.append(input("... "))
    lines[-1] = lines[-1][:-3]
    return "\n".join(lines).strip()


class Session:
    def __init__(self, model, convo, native=False):
        self.model, self.convo = model, convo
        self.native = native   
        self.context_limit = NUM_CTX
        self.mode = TOOLS
        self.sticky = 0    

    def turn(self, text, force=False):
        tools = force or self.mode == "on" or (
            self.mode != "off" and (self.sticky > 0 or bool(SERVER_TALK.search(text))))
        self.sticky = max(0, self.sticky - 1)
        self.convo.add("user", text)
        asked = len(self.convo.messages) - 1
        note = NATIVE_NOTE if self.native else TOOL_NOTE
        seen, ran = set(), 0
        while True:
            reply = Reply()
            messages = list(self.convo.messages)
            if tools:
                messages[asked] = {"role": "user", "content": note + text}
            emit("\n" + style("1;32", "Assistant> "))
            try:
                reply.stream(self.model, messages, tools=tools, native=self.native)
            finally:               
                if reply.calls:
                    self.convo.add("assistant", reply.text, tool_calls=reply.calls)
                elif reply.text:
                    self.convo.add("assistant", reply.text)
            print()
            self.check_context(reply.stats)

            wanted = [(command_of(c), True) for c in reply.calls]
            if not wanted and reply.command is not None:
                wanted = [(reply.command, False)]
            if not wanted:
                if not tools and EXEC_BLOCK.search(reply.text):
                    print("[not run: start your message with /run to allow commands]")
                return

            stop_now = False
            for cmd, is_call in wanted:    
                if stop_now or not tools:
                    result = "Not run."
                elif ran >= MAX_STEPS:
                    result, stop_now = "Not run: command limit reached.", True
                    print(f"[command limit of {MAX_STEPS} reached; send a message to continue]")
                elif cmd in seen:
                    result, stop_now = "Not run: you already ran that command.", True
                    print("[stopped: the model repeated a command]")
                else:
                    seen.add(cmd)
                    ran += 1
                    self.sticky = 3
                    result, stop_now = execute(cmd, self.convo)
                if is_call:
                    self.convo.add("tool", result, tool_name="run_command")
                else:
                    self.convo.add("user", result)
            if stop_now or not tools:
                return

    def check_context(self, stats):
        used = stats.get("prompt_eval_count", 0) + stats.get("eval_count", 0)
        if not used:
            return
        if not self.context_limit:
            try:
                for m in api("/api/ps").get("models", []):
                    if self.model in (m.get("name"), m.get("model")):
                        self.context_limit = m.get("context_length", 0)
            except (OllamaError, ValueError, OSError):
                pass
        if self.context_limit and used > 0.8 * self.context_limit:
            print(style("33", f"[context {used}/{self.context_limit} tokens: older messages will "
                              "soon be dropped. Type /compact, or restart with a larger AI_NUM_CTX]"))

    def compact(self):
        if not self.convo.messages:
            return print("Nothing to compact.")
        emit("[summarizing...] ")
        ask = {"role": "user", "content":
               "Summarize this conversation so you can continue it: goals, preferences, decisions, "
               "facts, commands run with key results, and next steps. Output only the summary."}
        reply = Reply().stream(self.model, self.convo.messages + [ask], show=False)
        if not reply.text.strip():
            return print("The model returned nothing; conversation unchanged.")
        self.convo.compact(reply.text.strip())
        print("done. The full transcript is still on disk.")


def stop(signum, frame):
    raise SystemExit(128 + signum)


def main():
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)   

    if os.geteuid() == 0:
        print("WARNING: running as root. Auto-run commands will have root privileges.")
        if input("Continue? [y/N] ").strip().lower() != "y":
            return

    models = [m["name"] for m in api("/api/tags").get("models", [])]
    if not models:
        sys.exit("No models found. Pull one first, e.g. 'ollama pull llama3.1'.")
    model = pick("Available models:", models)
    convo = choose_conversation(model)

    emit("Loading model... ")
    body = chat_body(model, [])
    body["stream"] = False
    body.pop("think", None)
    api("/api/chat", body)
    try:
        native = "tools" in api("/api/show", {"model": model}).get("capabilities", [])
    except OllamaError:
        native = False    
    session = Session(model, convo, native)
    print("ready" + (" (built-in tool calling)." if native else "."))
    print('Ctrl+C stops a reply. /run <request> or /tools on for command mode. /compact shrinks context. """ for multi-line. /exit quits.')

    for m in [m for m in convo.messages
              if m["role"] in ("user", "assistant") and m["content"]][-4:]:
        who = "You" if m["role"] == "user" else "Assistant"
        print(style("2", f"\n{who}> {clean(m['content'])[:300]}"))

    try:
        while True:
            try:
                text = read_message()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if text in ("/exit", "exit", "quit"):
                break
            if not text:
                continue
            try:
                if text.startswith("/tools"):
                    choice = text[6:].strip()
                    if choice in ("on", "off", "auto"):
                        session.mode, session.sticky = choice, 0
                    print(f"Command mode: {session.mode}   (/tools on | off | auto)")
                elif text == "/compact":
                    session.compact()
                elif text.startswith("/run "):
                    session.turn(text[5:].strip(), force=True)
                else:
                    session.turn(text)
            except KeyboardInterrupt:
                print("\n[stopped]")
            except OllamaError as e:
                print(f"\nERROR: {e}")
    finally:
        if convo.path:
            try:
                print(f"Saved: {convo.path}")
            except OSError:
                pass           


if __name__ == "__main__":
    try:
        main()
    except OllamaError as e:
        sys.exit(f"ERROR: {e}")
    except (EOFError, KeyboardInterrupt):
        print()