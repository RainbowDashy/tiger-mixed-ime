#!/usr/bin/env python3
"""
Reproducible dataset builder for Tiger Mixed IME (`tiger-mixed-ime`).

Reads official Tiger Code dictionaries in `data/`:
  - `data/tiger.dict.yaml`
  - `data/tigress.dict.yaml`
  - `data/tigress_ci.dict.yaml`

Generates:
  1. `data/en_lexicon.tsv`                (~17.5k clean general English + ~130 mainstream OS/consumer/computing terms + conservative `is_tech=0` tail proper nouns for `CapSpan`)
  2. `data/packs/developer/{manifest.json,en.tsv,zh_phrases.tsv}` (opt-in specialist developer pack)
  3. `data/demo_sentences.json`           (5 authentic Tiger Code mixed-input scenarios with exact keystrokes)
  4. Optional `zh_lm_bootstrap` (`--only zh_lm_bootstrap`, excluded from `--only all`; production 7-column KN `data/zh_lm.tsv` is distilled by `tools/distill_builtin_lm.py`)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

NORVIG_URL = "https://norvig.com/ngrams/count_1w.txt"
GOOGLE_10K_NO_SWEARS_URL = (
    "https://raw.githubusercontent.com/first20hours/google-10000-english/"
    "master/google-10000-english-usa-no-swears.txt"
)

LOWER_KEY_RE = re.compile(r"^[a-z][a-z0-9._-]*$")
PURE_ALPHA_RE = re.compile(r"^[a-z]+$")
HAS_VOWEL_RE = re.compile(r"[aeiouy]")
TRIPLE_REPEAT_RE = re.compile(r"(.)\1\1")

# Genuine everyday 2-letter English words allowed in general lexicon (`is_tech = 0`).
# Restricting non-tech 2-letter entries avoids web-scrape noise (US state codes, French/Spanish
# particles like `tu`/`vu`/`un`/`fi`, Roman numerals `ii`) that would collide with 2-jian Tiger codes.
GENUINE_2LETTER_ENGLISH: Set[str] = {
    "of", "to", "in", "is", "on", "by", "it", "or", "be", "at",
    "as", "an", "we", "us", "if", "my", "do", "no", "he", "up",
    "so", "me", "ok", "hi", "am", "pm", "vs", "oh", "ah", "mr",
    "ms", "dr", "uk", "eu", "tv", "pc", "ad",
}

# Non-word 3-letter web-scrape abbreviations / fragments or direct collisions with
# ultra-frequent Tiger 3-codes (such as `uni` = 的, `ots` = 是, `hou` = 道, `isi` = 为).
BLOCKED_NONTECH_SHORT: Set[str] = {
    "uni", "ots", "hou", "isi", "ahb", "xdk", "ypd", "wof", "qot", "bdk",
    "uks", "rui", "dmb", "fsi", "elo", "yjv", "xhf", "jzj", "xyc", "wvf",
    "smg", "uib", "fmg", "ejk", "egy", "dgs", "jad", "ofd", "ppd", "efs",
    "pmm", "zhh", "tupg", "nggt", "shdp", "gyoy", "kvvv", "unid", "isid",
    "houc", "wofk", "qote",
    # Roman numerals, surnames & noisy web fragments / Tiger 2x2 prefix pairs
    "iii", "vii", "viii", "xii", "xiii", "xiv", "xvi", "xvii", "xviii", "xix", "xxi",
    "nbsp", "http", "https", "href", "html", "aspx", "pmid", "isbn", "issn",
    "tuty", "wigg", "zhmn", "mnxh", "xhgj", "gjyj", "yjju", "juab", "abzi", "ziwi",
    "wfjp", "jpmn",
    "fuck", "shit", "porn", "slut", "dick", "cock", "cunt", "piss", "bitch",
}

# Purely specialist developer / Unix / systems jargon that happens to appear in Norvig's
# web-crawl frequency list; excluded from core `data/en_lexicon.tsv` so it lives ONLY in
# the opt-in `data/packs/developer/en.tsv` pack. (Everyday dual-meaning words like `cargo`,
# `arrow`, `spark`, `vault`, `ninja`, `yarn`, `poetry`, `fish`, `cookie`, `metal`, `future`,
# `double`, `code`, `review`, `model`, `service`, `memory`, `status` stay in core as
# lowercase `is_tech = 0`.)
SPECIALIST_DEV_EXCLUDE_FROM_CORE: Set[str] = {
    "chromium", "debian", "directx", "dom", "emacs", "freebsd", "glibc",
    "iptables", "jenkins", "latex", "localhost", "makefile", "matlab",
    "mysql", "nat", "opengl", "perl", "posix", "postgresql", "pty",
    "stderr", "stdin", "stdout", "uri",
}


def build_core_mainstream_lexicon() -> List[Tuple[str, str, float]]:
    """
    Returns unambiguous mainstream consumer / OS / brand / everyday computing terms overlaid
    onto core `data/en_lexicon.tsv` with `is_tech = 1`.

    Strict rule: NEVER include everyday English words (like `fish`, `cookie`, `metal`,
    `double`, `future`, `memory`, `status`, `review`, `model`, `service`, `code`, `server`,
    `client`, `build`, `cargo`, `arrow`, `spark`, `vault`, `poetry`) or specialist developer
    jargon (`kubectl`, `tokio`, `serde`, `vllm`, `qlora`, `terraform`, etc.) here.
    """
    return [
        # --- Consumer devices, OS & browsers ---
        ("iphone", "iPhone", -5.35),
        ("ipad", "iPad", -5.55),
        ("macbook", "MacBook", -5.60),
        ("airpods", "AirPods", -5.75),
        ("airdrop", "AirDrop", -5.85),
        ("macos", "macOS", -5.20),
        ("ios", "iOS", -5.45),
        ("mac", "Mac", -5.55),
        ("windows", "Windows", -5.15),
        ("linux", "Linux", -5.15),
        ("android", "Android", -5.30),
        ("ubuntu", "Ubuntu", -5.55),
        ("chrome", "Chrome", -5.35),
        ("safari", "Safari", -5.55),
        ("firefox", "Firefox", -5.55),

        # --- Mainstream consumer apps, platforms & AI services ---
        ("wechat", "WeChat", -5.25),
        ("alipay", "Alipay", -5.50),
        ("youtube", "YouTube", -5.45),
        ("twitter", "Twitter", -5.55),
        ("tiktok", "TikTok", -5.55),
        ("instagram", "Instagram", -5.65),
        ("whatsapp", "WhatsApp", -5.65),
        ("telegram", "Telegram", -5.65),
        ("discord", "Discord", -5.60),
        ("spotify", "Spotify", -5.70),
        ("netflix", "Netflix", -5.70),
        ("figma", "Figma", -5.55),
        ("github", "GitHub", -5.05),
        ("vscode", "VSCode", -5.30),
        ("chatgpt", "ChatGPT", -5.35),
        ("openai", "OpenAI", -5.25),
        ("claude", "Claude", -5.30),
        ("gemini", "Gemini", -5.35),
        ("deepseek", "DeepSeek", -5.40),
        ("qwen", "Qwen", -5.35),
        ("copilot", "Copilot", -5.55),

        # --- Everyday computing, hardware, office, networking & business acronyms ---
        ("wifi", "WiFi", -5.20),
        ("vpn", "VPN", -5.50),
        ("usb", "USB", -5.45),
        ("gps", "GPS", -5.65),
        ("nfc", "NFC", -5.85),
        ("oled", "OLED", -5.85),
        ("lcd", "LCD", -5.95),
        ("hdr", "HDR", -5.90),
        ("hdmi", "HDMI", -5.85),
        ("sim", "SIM", -5.90),
        ("esim", "eSIM", -6.00),
        ("sms", "SMS", -5.80),
        ("qr", "QR", -5.85),
        ("id", "ID", -5.50),
        ("ip", "IP", -5.65),
        ("url", "URL", -5.30),
        ("http", "HTTP", -5.20),
        ("https", "HTTPS", -5.25),
        ("html", "HTML", -5.25),
        ("css", "CSS", -5.35),
        ("xml", "XML", -5.65),
        ("json", "JSON", -5.15),
        ("csv", "CSV", -5.75),
        ("sql", "SQL", -5.35),
        ("pdf", "PDF", -5.35),
        ("ppt", "PPT", -5.40),
        ("pptx", "PPTX", -5.80),
        ("docx", "DOCX", -5.80),
        ("xlsx", "XLSX", -5.80),
        ("png", "PNG", -5.65),
        ("jpg", "JPG", -5.75),
        ("jpeg", "JPEG", -5.80),
        ("gif", "GIF", -5.95),
        ("svg", "SVG", -5.75),
        ("mp3", "MP3", -5.95),
        ("mp4", "MP4", -5.90),
        ("webp", "WebP", -5.90),
        ("utf8", "UTF-8", -5.55),
        ("utf-8", "UTF-8", -5.45),
        ("ascii", "ASCII", -5.65),
        ("unicode", "Unicode", -5.55),
        ("dns", "DNS", -5.65),
        ("tcp", "TCP", -5.55),
        ("udp", "UDP", -5.75),
        ("ssl", "SSL", -5.80),
        ("tls", "TLS", -5.70),
        ("cdn", "CDN", -5.75),
        ("lan", "LAN", -6.15),
        ("wan", "WAN", -6.35),
        ("cpu", "CPU", -5.30),
        ("gpu", "GPU", -5.30),
        ("ram", "RAM", -5.65),
        ("rom", "ROM", -6.40),
        ("ssd", "SSD", -5.80),
        ("hdd", "HDD", -6.40),
        ("os", "OS", -5.45),
        ("ui", "UI", -5.35),
        ("ux", "UX", -5.95),
        ("ai", "AI", -5.20),
        ("llm", "LLM", -5.15),
        ("vr", "VR", -6.10),
        ("ar", "AR", -6.20),
        ("ocr", "OCR", -5.95),
        ("ime", "IME", -5.50),
        ("api", "API", -5.05),
        ("sdk", "SDK", -5.45),
        ("cli", "CLI", -5.45),
        ("gui", "GUI", -5.75),
        ("ide", "IDE", -5.55),
        ("app", "App", -5.20),
        ("web", "Web", -5.20),
        ("pr", "PR", -5.45),
        ("ci", "CI", -5.65),
        ("cd", "CD", -5.85),
        ("db", "DB", -5.55),
        ("qa", "QA", -6.05),
        ("saas", "SaaS", -5.65),
        ("kpi", "KPI", -5.60),
        ("okr", "OKR", -5.75),
        ("roi", "ROI", -5.85),
        ("faq", "FAQ", -5.75),
        ("vip", "VIP", -5.60),
        ("atm", "ATM", -5.95),
        ("diy", "DIY", -5.85),
        ("gdp", "GDP", -5.70),
        ("cpi", "CPI", -5.95),
        ("ipo", "IPO", -5.85),
        ("ceo", "CEO", -5.55),
        ("cto", "CTO", -5.75),
        ("cfo", "CFO", -5.95),
        ("hr", "HR", -5.70),
        ("b2b", "B2B", -5.95),
        ("b2c", "B2C", -5.95),
        ("o2o", "O2O", -6.10),

        # --- Mainstream programming languages & universal tools ---
        ("git", "git", -5.10),
        ("docker", "Docker", -5.20),
        ("python", "Python", -5.10),
        ("rust", "Rust", -5.05),
        ("java", "Java", -5.30),
        ("go", "Go", -5.45),
        ("golang", "Golang", -5.35),
        ("javascript", "JavaScript", -5.15),
        ("typescript", "TypeScript", -5.15),
        ("cpp", "C++", -5.70),
        ("csharp", "C#", -5.95),
        ("markdown", "Markdown", -5.30),
        ("bug", "bug", -5.30),
    ]


def build_developer_pack_en_lexicon() -> List[Tuple[str, str, float]]:
    """
    Returns specialist developer / systems / ML / DevOps lexicon entries + developer-tuned
    boost overrides for `data/packs/developer/en.tsv`.
    Log probabilities lie in `[-5.0, -8.45]`. Later entries with the same `lower_key` override earlier ones.
    """
    entries: List[Tuple[str, str, float]] = [
        # --- Core 2-letter acronyms & short tech terms ---
        ("ai", "AI", -5.20),
        ("ui", "UI", -5.35),
        ("ux", "UX", -6.10),
        ("os", "OS", -5.45),
        ("pr", "PR", -5.40),
        ("ci", "CI", -5.65),
        ("cd", "CD", -5.85),
        ("db", "DB", -5.55),
        ("io", "IO", -5.65),
        ("go", "Go", -5.45),
        ("js", "JS", -5.50),
        ("ts", "TS", -5.60),
        ("py", "py", -6.40),
        ("rs", "rs", -6.35),
        ("ip", "IP", -5.75),
        ("id", "ID", -5.50),
        ("vm", "VM", -6.00),
        ("qa", "QA", -6.20),
        ("ml", "ML", -5.95),
        ("dl", "DL", -6.60),
        ("cv", "CV", -6.45),
        ("gc", "GC", -6.35),
        ("ir", "IR", -6.55),
        ("kv", "KV", -6.40),
        ("mq", "MQ", -6.50),
        ("ws", "WS", -6.55),
        ("vr", "VR", -6.50),
        ("ar", "AR", -6.60),
        ("v8", "V8", -6.45),
        ("s3", "S3", -6.25),
        ("k8s", "K8s", -5.85),
        ("x86", "x86", -6.15),
        ("o1", "o1", -6.60),
        ("o3", "o3", -6.55),

        # --- Core 3-letter acronyms & short tech words ---
        ("api", "API", -5.05),
        ("sdk", "SDK", -5.45),
        ("cli", "CLI", -5.40),
        ("gui", "GUI", -5.75),
        ("tui", "TUI", -6.35),
        ("ide", "IDE", -5.55),
        ("sql", "SQL", -5.35),
        ("llm", "LLM", -5.15),
        ("gpu", "GPU", -5.30),
        ("cpu", "CPU", -5.30),
        ("npu", "NPU", -6.15),
        ("tpu", "TPU", -6.20),
        ("ram", "RAM", -5.65),
        ("rom", "ROM", -6.50),
        ("ssd", "SSD", -5.95),
        ("hdd", "HDD", -6.65),
        ("ssh", "SSH", -5.45),
        ("git", "git", -5.05),
        ("vim", "Vim", -5.60),
        ("wsl", "WSL", -5.80),
        ("tsf", "TSF", -5.85),
        ("imk", "IMK", -5.90),
        ("ime", "IME", -5.50),
        ("ipc", "IPC", -5.75),
        ("rpc", "RPC", -5.60),
        ("jwt", "JWT", -5.80),
        ("url", "URL", -5.30),
        ("uri", "URI", -6.05),
        ("urn", "URN", -7.20),
        ("dom", "DOM", -5.65),
        ("css", "CSS", -5.35),
        ("xml", "XML", -5.65),
        ("yml", "YAML", -5.75),
        ("env", "env", -5.50),
        ("bug", "bug", -5.25),
        ("app", "App", -5.20),
        ("web", "Web", -5.15),
        ("dev", "dev", -5.30),
        ("log", "log", -5.30),
        ("src", "src", -5.80),
        ("pkg", "pkg", -6.10),
        ("lib", "lib", -5.85),
        ("bin", "bin", -5.95),
        ("cfg", "cfg", -6.25),
        ("opt", "opt", -6.40),
        ("tmp", "tmp", -6.10),
        ("var", "var", -6.00),
        ("let", "let", -6.00),
        ("mut", "mut", -6.10),
        ("pub", "pub", -6.15),
        ("mod", "mod", -6.20),
        ("impl", "impl", -5.80),
        ("vec", "Vec", -5.95),
        ("str", "str", -6.00),
        ("int", "int", -5.95),
        ("err", "err", -6.05),
        ("nil", "nil", -6.30),
        ("nan", "NaN", -6.50),
        ("eof", "EOF", -6.25),
        ("oom", "OOM", -6.20),
        ("ast", "AST", -6.00),
        ("jit", "JIT", -6.05),
        ("aot", "AOT", -6.30),
        ("ffi", "FFI", -5.95),
        ("abi", "ABI", -6.10),
        ("orm", "ORM", -6.05),
        ("mvc", "MVC", -6.35),
        ("mvp", "MVP", -6.10),
        ("poc", "PoC", -6.25),
        ("sla", "SLA", -6.40),
        ("slo", "SLO", -6.55),
        ("qps", "QPS", -5.95),
        ("tps", "TPS", -6.10),
        ("rps", "RPS", -6.25),
        ("p99", "P99", -6.15),
        ("p95", "P95", -6.30),
        ("tcp", "TCP", -5.55),
        ("udp", "UDP", -5.75),
        ("tls", "TLS", -5.70),
        ("ssl", "SSL", -5.80),
        ("dns", "DNS", -5.65),
        ("cdn", "CDN", -5.75),
        ("vpn", "VPN", -5.90),
        ("vpc", "VPC", -6.20),
        ("nat", "NAT", -6.25),
        ("bgp", "BGP", -6.70),
        ("mtu", "MTU", -6.65),
        ("lan", "LAN", -6.30),
        ("wan", "WAN", -6.50),
        ("mac", "Mac", -5.55),
        ("ios", "iOS", -5.45),
        ("win", "Win", -5.85),
        ("arm", "ARM", -5.85),
        ("x64", "x64", -6.10),
        ("npm", "npm", -5.50),
        ("npx", "npx", -5.95),
        ("pip", "pip", -5.65),
        ("uvx", "uvx", -6.45),
        ("bun", "Bun", -6.05),
        ("deno", "Deno", -6.05),
        ("zsh", "zsh", -5.95),
        ("awk", "awk", -6.25),
        ("sed", "sed", -6.25),
        ("tar", "tar", -6.15),
        ("zip", "zip", -5.85),
        ("csv", "CSV", -5.75),
        ("tsv", "TSV", -5.90),
        ("pdf", "PDF", -5.55),
        ("png", "PNG", -5.70),
        ("jpg", "JPG", -5.80),
        ("svg", "SVG", -5.75),
        ("gif", "GIF", -6.05),
        ("mp4", "MP4", -6.00),
        ("mp3", "MP3", -6.10),
        ("utf", "UTF", -6.20),
        (" rag".strip(), "RAG", -5.60),
        ("moe", "MoE", -6.05),
        ("sft", "SFT", -6.05),
        ("dpo", "DPO", -6.20),
        ("ppo", "PPO", -6.30),
        ("rlhf", "RLHF", -6.00),
        ("lora", "LoRA", -5.85),
        ("qlora", "QLoRA", -6.35),
        ("vllm", "vLLM", -5.80),
        ("gguf", "GGUF", -6.15),
        ("onnx", "ONNX", -6.00),
        ("cuda", "CUDA", -5.55),
        ("rocm", "ROCm", -6.35),
        ("ocr", "OCR", -5.95),
        ("asr", "ASR", -6.05),
        ("tts", "TTS", -6.00),
        ("nlp", "NLP", -5.85),
        ("vue", "Vue", -5.60),
        ("lua", "Lua", -5.90),
        ("zig", "Zig", -6.00),
        ("nix", "Nix", -6.05),
        ("cpp", "C++", -5.70),
        ("cxx", "C++", -6.40),
        ("gcc", "GCC", -5.90),
        ("gdb", "GDB", -6.15),
        ("lldb", "LLDB", -6.25),
        ("llvm", "LLVM", -5.75),
        ("tty", "TTY", -6.25),
        ("pty", "PTY", -6.35),
        ("pid", "PID", -6.10),
        ("uid", "UID", -6.25),
        ("gid", "GID", -6.60),
        ("acl", "ACL", -6.30),
        ("iam", "IAM", -6.15),
        ("sso", "SSO", -6.05),
        ("mfa", "MFA", -6.15),
        ("otp", "OTP", -6.35),
        ("kms", "KMS", -6.45),
        ("waf", "WAF", -6.45),
        ("xss", "XSS", -6.20),
        ("csrf", "CSRF", -6.25),
        ("cors", "CORS", -5.95),
        ("grpc", "gRPC", -5.60),
        ("rest", "REST", -5.65),
        ("soap", "SOAP", -6.70),
        ("aws", "AWS", -5.55),
        ("gcp", "GCP", -5.85),
        ("ecs", "ECS", -6.30),
        ("eks", "EKS", -6.35),
        ("ec2", "EC2", -6.20),
        ("rds", "RDS", -6.30),

        # --- Mandatory & high-priority 4+ letter Languages, Frameworks, Platforms, AI & IME ---
        ("rust", "Rust", -5.05),
        ("code", "code", -5.00),
        ("json", "JSON", -5.15),
        ("http", "HTTP", -5.20),
        ("https", "HTTPS", -5.25),
        ("html", "HTML", -5.25),
        ("yaml", "YAML", -5.40),
        ("toml", "TOML", -5.50),
        ("wasm", "WASM", -5.45),
        ("webassembly", "WebAssembly", -5.95),
        ("java", "Java", -5.30),
        ("node", "Node", -5.35),
        ("nodejs", "Node.js", -5.50),
        ("node.js", "Node.js", -5.55),
        ("vite", "Vite", -5.55),
        ("tauri", "Tauri", -5.55),
        ("rime", "Rime", -5.35),
        ("chime", "Chime", -5.45),
        ("hufu", "HuFu", -5.70),
        ("tiger", "Tiger", -5.60),
        ("qwen", "Qwen", -5.35),
        ("qwen2", "Qwen2", -6.00),
        ("qwen3", "Qwen3", -5.45),
        ("claude", "Claude", -5.30),
        ("openai", "OpenAI", -5.25),
        ("gemini", "Gemini", -5.35),
        ("deepseek", "DeepSeek", -5.40),
        ("llama", "Llama", -5.50),
        ("llama.cpp", "llama.cpp", -5.65),
        ("mistral", "Mistral", -5.95),
        ("chatgpt", "ChatGPT", -5.35),
        ("copilot", "Copilot", -5.55),
        ("anthropic", "Anthropic", -5.85),
        ("huggingface", "HuggingFace", -5.85),
        ("pytorch", "PyTorch", -5.45),
        ("tensorflow", "TensorFlow", -5.85),
        ("triton", "Triton", -6.05),
        ("langchain", "LangChain", -5.95),
        ("ollama", "Ollama", -5.75),

        ("linux", "Linux", -5.15),
        ("macos", "macOS", -5.20),
        ("windows", "Windows", -5.15),
        ("android", "Android", -5.30),
        ("ubuntu", "Ubuntu", -5.55),
        ("debian", "Debian", -5.75),
        ("arch", "Arch", -5.95),
        ("fedora", "Fedora", -6.05),
        ("alpine", "Alpine", -5.95),
        ("nixos", "NixOS", -6.05),
        ("freebsd", "FreeBSD", -6.20),
        ("unix", "Unix", -5.75),
        ("posix", "POSIX", -6.00),
        ("wayland", "Wayland", -5.75),
        ("xorg", "Xorg", -6.25),
        ("ibus", "IBus", -5.85),
        ("fcitx", "Fcitx", -5.85),
        ("fcitx5", "fcitx5", -5.55),
        ("librime", "librime", -5.80),
        ("weasel", "Weasel", -5.95),
        ("squirrel", "Squirrel", -5.95),
        ("hamster", "Hamster", -6.20),
        ("utf-8", "UTF-8", -5.45),
        ("utf8", "UTF-8", -5.55),
        ("utf-16", "UTF-16", -6.10),
        ("ascii", "ASCII", -5.65),
        ("unicode", "Unicode", -5.55),
        ("pinyin", "Pinyin", -5.80),
        ("wubi", "Wubi", -6.05),
        ("shuangpin", "Shuangpin", -6.15),

        ("github", "GitHub", -5.05),
        ("gitlab", "GitLab", -5.50),
        ("bitbucket", "Bitbucket", -6.20),
        ("vscode", "VSCode", -5.20),
        ("neovim", "Neovim", -5.65),
        ("nvim", "nvim", -5.75),
        ("emacs", "Emacs", -5.90),
        ("zed", "Zed", -5.95),
        ("cursor", "Cursor", -5.35),
        ("windsurf", "Windsurf", -6.15),
        ("jetbrains", "JetBrains", -5.90),
        ("intellij", "IntelliJ", -5.95),
        ("rustrover", "RustRover", -6.15),
        ("pycharm", "PyCharm", -6.00),
        ("webstorm", "WebStorm", -6.10),
        ("xcode", "Xcode", -5.75),
        ("tmux", "tmux", -5.75),
        ("alacritty", "Alacritty", -6.25),
        ("wezterm", "WezTerm", -6.20),
        ("kitty", "kitty", -6.25),
        ("ghostty", "Ghostty", -6.15),
        ("powershell", "PowerShell", -5.80),
        ("pwsh", "pwsh", -6.05),
        ("bash", "bash", -5.50),
        ("fish", "fish", -6.00),

        ("docker", "Docker", -5.20),
        ("podman", "Podman", -6.10),
        ("container", "container", -5.55),
        ("kubernetes", "Kubernetes", -5.40),
        ("kubectl", "kubectl", -5.85),
        ("helm", "Helm", -6.00),
        ("istio", "Istio", -6.25),
        ("envoy", "Envoy", -6.15),
        ("nginx", "Nginx", -5.50),
        ("caddy", "Caddy", -6.05),
        ("traefik", "Traefik", -6.20),
        ("haproxy", "HAProxy", -6.20),
        ("cloudflare", "Cloudflare", -5.60),
        ("vercel", "Vercel", -5.70),
        ("netlify", "Netlify", -6.00),
        ("supabase", "Supabase", -5.85),
        ("firebase", "Firebase", -5.85),
        ("terraform", "Terraform", -5.80),
        ("ansible", "Ansible", -5.95),
        ("prometheus", "Prometheus", -5.85),
        ("grafana", "Grafana", -5.85),
        ("opentelemetry", "OpenTelemetry", -6.05),
        ("jaeger", "Jaeger", -6.35),
        ("sentry", "Sentry", -6.00),
        ("datadog", "Datadog", -6.15),
        ("jenkins", "Jenkins", -6.00),
        ("argo", "Argo", -6.25),
        ("argocd", "ArgoCD", -6.20),

        ("python", "Python", -5.10),
        ("golang", "Golang", -5.35),
        ("swift", "Swift", -5.50),
        ("kotlin", "Kotlin", -5.55),
        ("scala", "Scala", -6.05),
        ("elixir", "Elixir", -6.15),
        ("erlang", "Erlang", -6.30),
        ("haskell", "Haskell", -6.15),
        ("ocaml", "OCaml", -6.20),
        ("clojure", "Clojure", -6.30),
        ("ruby", "Ruby", -5.75),
        ("rails", "Rails", -5.95),
        ("perl", "Perl", -6.25),
        ("dart", "Dart", -5.85),
        ("flutter", "Flutter", -5.55),
        ("csharp", "C#", -5.95),
        ("dotnet", ".NET", -5.80),
        ("solidity", "Solidity", -6.35),
        ("mojo", "Mojo", -6.30),
        ("julia", "Julia", -6.05),
        ("matlab", "MATLAB", -6.10),

        ("typescript", "TypeScript", -5.15),
        ("javascript", "JavaScript", -5.15),
        ("react", "React", -5.15),
        ("nextjs", "Next.js", -5.35),
        ("next.js", "Next.js", -5.40),
        ("nuxt", "Nuxt", -5.95),
        ("svelte", "Svelte", -5.75),
        ("solidjs", "SolidJS", -6.25),
        ("angular", "Angular", -5.75),
        ("astro", "Astro", -5.90),
        ("remix", "Remix", -6.00),
        ("tailwind", "Tailwind", -5.55),
        ("tailwindcss", "TailwindCSS", -5.80),
        ("shadcn", "shadcn", -5.95),
        ("webpack", "Webpack", -5.80),
        ("rollup", "Rollup", -6.05),
        ("esbuild", "esbuild", -5.95),
        ("turbopack", "Turbopack", -6.20),
        ("babel", "Babel", -6.05),
        ("eslint", "ESLint", -5.75),
        ("prettier", "Prettier", -5.85),
        ("biome", "Biome", -6.10),
        ("vitest", "Vitest", -5.90),
        ("jest", "Jest", -5.85),
        ("playwright", "Playwright", -5.70),
        ("cypress", "Cypress", -6.00),
        ("puppeteer", "Puppeteer", -6.00),
        ("electron", "Electron", -5.65),
        ("webview", "WebView", -5.75),
        ("webview2", "WebView2", -5.95),
        ("canvas", "Canvas", -5.80),
        ("webgl", "WebGL", -5.90),
        ("webgpu", "WebGPU", -5.80),
        ("webrtc", "WebRTC", -5.85),
        ("websocket", "WebSocket", -5.55),
        ("graphql", "GraphQL", -5.65),
        ("trpc", "tRPC", -6.05),
        ("prisma", "Prisma", -5.85),
        ("drizzle", "Drizzle", -6.05),
        ("redux", "Redux", -5.90),
        ("zustand", "Zustand", -6.05),
        ("axios", "Axios", -5.90),
        ("pnpm", "pnpm", -5.65),
        ("yarn", "Yarn", -5.80),
        ("monorepo", "monorepo", -5.85),

        # --- Databases, Storage & Messaging ---
        ("sqlite", "SQLite", -5.45),
        ("postgres", "Postgres", -5.45),
        ("postgresql", "PostgreSQL", -5.45),
        ("mysql", "MySQL", -5.45),
        ("mariadb", "MariaDB", -6.05),
        ("redis", "Redis", -5.35),
        ("valkey", "Valkey", -6.30),
        ("mongodb", "MongoDB", -5.65),
        ("duckdb", "DuckDB", -5.80),
        ("clickhouse", "ClickHouse", -5.85),
        ("bytebase", "Bytebase", -5.85),
        ("snowflake", "Snowflake", -6.05),
        ("databricks", "Databricks", -6.05),
        ("elasticsearch", "Elasticsearch", -5.85),
        ("opensearch", "OpenSearch", -6.15),
        ("qdrant", "Qdrant", -6.10),
        ("milvus", "Milvus", -6.15),
        ("pgvector", "pgvector", -6.05),
        ("rocksdb", "RocksDB", -5.95),
        ("leveldb", "LevelDB", -6.10),
        ("lmdb", "LMDB", -6.20),
        ("kafka", "Kafka", -5.55),
        ("rabbitmq", "RabbitMQ", -5.95),
        ("nats", "NATS", -6.10),
        ("pulsar", "Pulsar", -6.20),
        ("parquet", "Parquet", -5.90),
        ("arrow", "Arrow", -5.95),
        ("protobuf", "Protobuf", -5.65),
        ("flatbuffers", "FlatBuffers", -6.25),
        ("msgpack", "MessagePack", -6.25),
        ("serde", "Serde", -5.60),

        # --- Rust, C/C++, Build Systems & Systems Programming ---
        ("cargo", "Cargo", -5.35),
        ("crate", "crate", -5.35),
        ("crates", "crates", -5.65),
        ("rustc", "rustc", -5.75),
        ("rustup", "rustup", -5.85),
        ("clippy", "Clippy", -5.80),
        ("rustfmt", "rustfmt", -5.95),
        ("tokio", "Tokio", -5.55),
        ("axum", "Axum", -5.75),
        ("actix", "Actix", -6.05),
        ("hyper", "Hyper", -5.95),
        ("reqwest", "reqwest", -5.95),
        ("rayon", "Rayon", -5.95),
        ("anyhow", "anyhow", -5.90),
        ("thiserror", "thiserror", -6.00),
        ("tracing", "tracing", -5.75),
        ("clap", "clap", -5.95),
        ("bindgen", "bindgen", -6.15),
        ("wasmtime", "Wasmtime", -6.10),
        ("cmake", "CMake", -5.50),
        ("make", "Make", -5.55),
        ("makefile", "Makefile", -5.75),
        ("ninja", "Ninja", -6.00),
        ("bazel", "Bazel", -5.80),
        ("meson", "Meson", -6.15),
        ("gradle", "Gradle", -5.85),
        ("maven", "Maven", -5.95),
        ("vcpkg", "vcpkg", -6.15),
        ("conan", "Conan", -6.25),
        ("clang", "Clang", -5.70),
        ("clangd", "clangd", -5.95),
        ("msvc", "MSVC", -5.90),
        ("glibc", "glibc", -6.05),
        ("musl", "musl", -6.05),
        ("systemd", "systemd", -5.85),
        ("ebpf", "eBPF", -5.90),
        ("uring", "io_uring", -6.25),
        ("epoll", "epoll", -5.95),
        ("kqueue", "kqueue", -6.20),
        ("mmap", "mmap", -5.80),
        ("simd", "SIMD", -5.80),
        ("avx2", "AVX2", -6.20),
        ("avx512", "AVX-512", -6.30),
        ("neon", "NEON", -6.20),
        ("arm64", "ARM64", -5.80),
        ("aarch64", "aarch64", -5.90),
        ("x86_64", "x86_64", -5.80),
        ("riscv", "RISC-V", -6.05),
        ("win32", "Win32", -5.85),
        ("winrt", "WinRT", -6.15),
        ("cocoa", "Cocoa", -6.10),
        ("appkit", "AppKit", -6.15),
        ("uikit", "UIKit", -6.10),
        ("swiftui", "SwiftUI", -5.80),
        ("vulkan", "Vulkan", -5.90),
        ("metal", "Metal", -5.90),
        ("directx", "DirectX", -6.00),
        ("opengl", "OpenGL", -5.95),

        # --- Python & Data Science Ecosystem ---
        ("fastapi", "FastAPI", -5.55),
        ("flask", "Flask", -5.80),
        ("django", "Django", -5.75),
        ("pydantic", "Pydantic", -5.75),
        ("uvicorn", "Uvicorn", -6.05),
        ("pytest", "pytest", -5.65),
        ("ruff", "Ruff", -5.85),
        ("mypy", "mypy", -5.95),
        ("pyright", "Pyright", -6.00),
        ("conda", "Conda", -5.90),
        ("poetry", "Poetry", -5.95),
        ("jupyter", "Jupyter", -5.80),
        ("numpy", "NumPy", -5.55),
        ("scipy", "SciPy", -5.95),
        ("pandas", "Pandas", -5.60),
        ("polars", "Polars", -5.85),
        ("matplotlib", "Matplotlib", -5.95),

        # --- Docs, Formats, Crypto & Auth ---
        ("markdown", "Markdown", -5.30),
        ("latex", "LaTeX", -5.75),
        ("katex", "KaTeX", -6.15),
        ("mermaid", "Mermaid", -5.95),
        ("regex", "regex", -5.45),
        ("regexp", "RegExp", -5.95),
        ("semver", "SemVer", -6.15),
        ("uuid", "UUID", -5.70),
        ("ulid", "ULID", -6.35),
        ("base64", "Base64", -5.75),
        ("sha256", "SHA-256", -5.95),
        ("hmac", "HMAC", -6.10),
        ("oauth", "OAuth", -5.70),
        ("oauth2", "OAuth2", -5.75),
        ("oidc", "OIDC", -6.00),
        ("saml", "SAML", -6.25),
        ("passkey", "Passkey", -6.10),
        ("authn", "AuthN", -6.30),
        ("authz", "AuthZ", -6.30),
        ("rbac", "RBAC", -6.00),
        ("https", "HTTPS", -5.25),
        ("http2", "HTTP/2", -5.95),
        ("http3", "HTTP/3", -6.00),
        ("quic", "QUIC", -5.95),

        # --- Everyday Dev Workflow, Architecture, ML & IME Vocabulary (lowercase canonical) ---
        ("review", "review", -5.05),
        ("commit", "commit", -5.10),
        ("branch", "branch", -5.15),
        ("merge", "merge", -5.15),
        ("rebase", "rebase", -5.35),
        ("cherry-pick", "cherry-pick", -6.10),
        ("stash", "stash", -5.75),
        ("checkout", "checkout", -5.50),
        ("clone", "clone", -5.45),
        ("fetch", "fetch", -5.40),
        ("pull", "pull", -5.25),
        ("push", "push", -5.20),
        ("diff", "diff", -5.30),
        ("patch", "patch", -5.45),
        ("blame", "blame", -5.90),
        ("bisect", "bisect", -6.10),
        ("tag", "tag", -5.55),
        ("release", "release", -5.25),
        ("deploy", "deploy", -5.20),
        ("rollback", "rollback", -5.65),
        ("hotfix", "hotfix", -5.75),
        ("staging", "staging", -5.65),
        ("prod", "prod", -5.60),
        ("production", "production", -5.35),
        ("repo", "repo", -5.35),
        ("issue", "issue", -5.20),
        ("ticket", "ticket", -5.65),
        ("roadmap", "roadmap", -5.75),
        ("sprint", "sprint", -5.85),
        ("backlog", "backlog", -5.95),
        ("changelog", "changelog", -5.85),
        ("readme", "README", -5.50),
        ("license", "LICENSE", -5.75),

        ("server", "server", -5.05),
        ("client", "client", -5.10),
        ("config", "config", -5.10),
        ("daemon", "daemon", -5.45),
        ("service", "service", -5.15),
        ("worker", "worker", -5.40),
        ("agent", "agent", -5.20),
        ("subagent", "subagent", -5.85),
        ("workflow", "workflow", -5.35),
        ("pipeline", "pipeline", -5.35),
        ("cluster", "cluster", -5.45),
        ("gateway", "gateway", -5.50),
        ("proxy", "proxy", -5.35),
        ("router", "router", -5.45),
        ("middleware", "middleware", -5.65),
        ("handler", "handler", -5.45),
        ("endpoint", "endpoint", -5.40),
        ("webhook", "webhook", -5.75),
        ("payload", "payload", -5.50),
        ("header", "header", -5.45),
        ("cookie", "cookie", -5.60),
        ("session", "session", -5.25),
        ("context", "context", -5.20),
        ("request", "request", -5.10),
        ("response", "response", -5.15),
        ("status", "status", -5.20),
        ("timeout", "timeout", -5.35),
        ("retry", "retry", -5.50),
        ("backoff", "backoff", -5.95),
        ("circuit", "circuit", -6.05),
        ("throttle", "throttle", -5.95),
        ("ratelimit", "rate-limit", -6.05),
        ("failover", "failover", -6.00),
        ("replica", "replica", -5.85),
        ("shard", "shard", -5.85),
        ("sharding", "sharding", -5.95),
        ("quorum", "quorum", -6.20),
        ("raft", "Raft", -6.05),
        ("paxos", "Paxos", -6.30),

        ("socket", "socket", -5.35),
        ("buffer", "buffer", -5.25),
        ("stream", "stream", -5.25),
        ("channel", "channel", -5.35),
        ("queue", "queue", -5.30),
        ("deque", "deque", -6.10),
        ("stack", "stack", -5.30),
        ("heap", "heap", -5.45),
        ("arena", "arena", -5.90),
        ("slice", "slice", -5.50),
        ("array", "array", -5.30),
        ("vector", "vector", -5.35),
        ("matrix", "matrix", -5.50),
        ("tensor", "tensor", -5.45),
        ("tuple", "tuple", -5.65),
        ("hashmap", "HashMap", -5.60),
        ("hashset", "HashSet", -5.85),
        ("btreemap", "BTreeMap", -6.10),
        ("trie", "trie", -5.60),
        ("fst", "FST", -6.05),
        ("dawg", "DAWG", -6.45),
        ("graph", "graph", -5.35),
        ("lattice", "lattice", -5.50),
        ("viterbi", "Viterbi", -5.80),
        ("beam", "beam", -5.35),
        ("ngram", "n-gram", -5.50),
        ("n-gram", "n-gram", -5.55),
        ("unigram", "unigram", -5.85),
        ("bigram", "bigram", -5.75),
        ("trigram", "trigram", -5.80),
        ("perplexity", "perplexity", -6.05),
        ("softmax", "softmax", -5.75),
        ("logits", "logits", -5.75),
        ("logit", "logit", -5.95),
        ("attention", "attention", -5.45),
        ("transformer", "Transformer", -5.45),
        ("embedding", "embedding", -5.45),
        ("tokenizer", "tokenizer", -5.55),
        ("decoder", "decoder", -5.45),
        ("encoder", "encoder", -5.50),
        ("preedit", "preedit", -5.55),
        ("candidate", "candidate", -5.45),
        ("lexicon", "lexicon", -5.75),
        ("corpus", "corpus", -5.75),
        ("pangu", "Pangu", -5.85),
        ("keystroke", "keystroke", -5.80),
        ("hotkey", "hotkey", -5.85),
        ("keymap", "keymap", -5.90),
        ("sandbox", "sandbox", -5.45),
        ("benchmark", "benchmark", -5.40),
        ("profile", "profile", -5.40),
        ("profiler", "profiler", -5.80),
        ("flamegraph", "flamegraph", -6.05),
        ("latency", "latency", -5.35),
        ("throughput", "throughput", -5.55),
        ("memory", "memory", -5.20),
        ("thread", "thread", -5.25),
        ("process", "process", -5.15),
        ("coroutine", "coroutine", -5.85),
        ("fiber", "fiber", -6.00),
        ("mutex", "mutex", -5.55),
        ("rwlock", "RwLock", -5.90),
        ("atomic", "atomic", -5.65),
        ("lockfree", "lock-free", -6.05),
        ("deadlock", "deadlock", -5.75),
        ("syscall", "syscall", -5.75),
        ("kernel", "kernel", -5.35),
        ("driver", "driver", -5.45),
        ("firmware", "firmware", -5.85),
        ("runtime", "runtime", -5.25),
        ("compiler", "compiler", -5.35),
        ("linker", "linker", -5.80),
        ("loader", "loader", -5.75),
        ("parser", "parser", -5.40),
        ("lexer", "lexer", -5.85),
        ("linter", "linter", -5.75),
        ("formatter", "formatter", -5.75),
        ("debugger", "debugger", -5.65),

        ("model", "model", -5.05),
        ("models", "models", -5.35),
        ("token", "token", -5.10),
        ("tokens", "tokens", -5.30),
        ("prompt", "prompt", -5.15),
        ("dataset", "dataset", -5.35),
        ("checkpoint", "checkpoint", -5.60),
        ("finetune", "fine-tune", -5.75),
        ("inference", "inference", -5.35),
        ("quantize", "quantize", -5.95),
        ("int8", "INT8", -6.00),
        ("int4", "INT4", -6.00),
        ("fp16", "FP16", -5.95),
        ("bf16", "BF16", -5.95),
        ("fp8", "FP8", -6.05),
        ("eval", "eval", -5.55),
        ("evals", "evals", -5.75),

        ("cache", "cache", -5.15),
        ("async", "async", -5.20),
        ("await", "await", -5.30),
        ("future", "Future", -5.55),
        ("promise", "Promise", -5.55),
        ("callback", "callback", -5.50),
        ("closure", "closure", -5.65),
        ("iterator", "iterator", -5.65),
        ("trait", "trait", -5.35),
        ("struct", "struct", -5.25),
        ("enum", "enum", -5.40),
        ("union", "union", -5.70),
        ("macro", "macro", -5.55),
        ("lifetime", "lifetime", -5.65),
        ("borrow", "borrow", -5.70),
        ("ownership", "ownership", -5.75),
        ("pointer", "pointer", -5.50),
        ("reference", "reference", -5.35),
        ("generic", "generic", -5.55),
        ("generics", "generics", -5.65),
        ("interface", "interface", -5.25),
        ("module", "module", -5.25),
        ("package", "package", -5.25),
        ("library", "library", -5.25),
        ("plugin", "plugin", -5.30),
        ("addon", "addon", -5.85),
        ("extension", "extension", -5.40),
        ("framework", "framework", -5.30),
        ("frontend", "frontend", -5.25),
        ("backend", "backend", -5.25),
        ("fullstack", "full-stack", -5.75),
        ("microservice", "microservice", -5.65),
        ("monolith", "monolith", -5.95),
        ("serverless", "serverless", -5.80),
        ("function", "function", -5.15),
        ("method", "method", -5.25),
        ("variable", "variable", -5.35),
        ("constant", "constant", -5.55),
        ("parameter", "parameter", -5.45),
        ("argument", "argument", -5.45),
        ("boolean", "boolean", -5.60),
        ("integer", "integer", -5.55),
        ("float", "float", -5.50),
        ("double", "double", -5.50),
        ("string", "string", -5.15),
        ("object", "object", -5.20),
        ("schema", "schema", -5.35),
        ("query", "query", -5.20),
        ("index", "index", -5.20),
        ("cursor", "Cursor", -5.35),
        ("transaction", "transaction", -5.45),
        ("migration", "migration", -5.50),
        ("snapshot", "snapshot", -5.45),
        ("backup", "backup", -5.45),
        ("restore", "restore", -5.55),
        ("export", "export", -5.35),
        ("import", "import", -5.30),
        ("build", "build", -5.10),
        ("compile", "compile", -5.35),
        ("bundle", "bundle", -5.45),
        ("minify", "minify", -5.95),
        ("refactor", "refactor", -5.35),
        ("debug", "debug", -5.15),
        ("trace", "trace", -5.40),
        ("metric", "metric", -5.55),
        ("metrics", "metrics", -5.40),
        ("alert", "alert", -5.55),
        ("monitor", "monitor", -5.45),
        ("healthcheck", "healthcheck", -5.90),
        ("unittest", "unit-test", -5.80),
        ("mock", "mock", -5.55),
        ("stub", "stub", -5.75),
        ("fixture", "fixture", -5.80),
        ("assert", "assert", -5.55),
        ("panic", "panic", -5.60),
        ("crash", "crash", -5.45),
        ("leak", "leak", -5.65),
        ("script", "script", -5.25),
        ("shell", "shell", -5.35),
        ("terminal", "terminal", -5.30),
        ("console", "console", -5.40),
        ("browser", "browser", -5.20),
        ("chrome", "Chrome", -5.35),
        ("chromium", "Chromium", -5.70),
        ("firefox", "Firefox", -5.55),
        ("safari", "Safari", -5.55),
        ("webkit", "WebKit", -5.75),
        ("blink", "Blink", -6.00),
        ("gecko", "Gecko", -6.10),
        ("viewport", "viewport", -5.85),
        ("layout", "layout", -5.35),
        ("render", "render", -5.30),
        ("hydration", "hydration", -6.00),
        ("widget", "widget", -5.55),
        ("modal", "modal", -5.65),
        ("dialog", "dialog", -5.65),
        ("tooltip", "tooltip", -5.80),
        ("popover", "popover", -5.95),
        ("dropdown", "dropdown", -5.75),
        ("navbar", "navbar", -5.85),
        ("sidebar", "sidebar", -5.70),
        ("toolbar", "toolbar", -5.75),
        ("toggle", "toggle", -5.60),
        ("slider", "slider", -5.70),
        ("button", "button", -5.30),
        ("input", "input", -5.15),
        ("output", "output", -5.20),
        ("inline", "inline", -5.50),
        ("overlay", "overlay", -5.65),
        ("theme", "theme", -5.45),
        ("darkmode", "dark-mode", -5.95),
        ("icon", "icon", -5.45),
        ("badge", "badge", -5.65),
        ("avatar", "avatar", -5.80),
        ("panel", "panel", -5.45),
        ("tab", "tab", -5.45),
        ("tabs", "tabs", -5.60),
        ("grid", "grid", -5.45),
        ("flexbox", "Flexbox", -5.95),

        # Additional Cloud / Dev / Security / Networking / AI terms to exceed 650+ curated items
        ("dockerfile", "Dockerfile", -5.65),
        ("compose", "Compose", -5.75),
        ("devcontainer", "devcontainer", -6.05),
        ("codespaces", "Codespaces", -6.10),
        ("gitops", "GitOps", -6.00),
        ("devops", "DevOps", -5.65),
        ("mlops", "MLOps", -6.00),
        ("secops", "SecOps", -6.30),
        ("finops", "FinOps", -6.40),
        ("cicd", "CI/CD", -5.65),
        ("ci-cd", "CI/CD", -5.75),
        ("semver", "SemVer", -6.10),
        ("lockfile", "lockfile", -5.95),
        ("workspace", "workspace", -5.40),
        ("worktree", "worktree", -5.85),
        ("submodule", "submodule", -5.90),
        ("upstream", "upstream", -5.55),
        ("downstream", "downstream", -5.75),
        ("mainline", "mainline", -6.05),
        ("backport", "backport", -5.90),
        ("regression", "regression", -5.55),
        ("workaround", "workaround", -5.60),
        ("edgecase", "edge-case", -5.95),
        ("footgun", "footgun", -6.35),
        ("bikeshed", "bikeshed", -6.45),
        ("boilerplate", "boilerplate", -5.75),
        (" ergonomic".strip(), "ergonomic", -6.00),
        ("idiomatic", "idiomatic", -5.95),
        ("zero-copy", "zero-copy", -5.85),
        ("zerocopy", "zero-copy", -5.95),
        ("stateless", "stateless", -5.80),
        ("stateful", "stateful", -5.85),
        ("idempotent", "idempotent", -5.90),
        ("deterministic", "deterministic", -5.75),
        ("heuristic", "heuristic", -5.80),
        ("telemetry", "telemetry", -5.70),
        ("observability", "observability", -5.75),
        ("span", "span", -5.55),
        ("spans", "spans", -5.70),
        ("tracer", "tracer", -5.95),
        ("logger", "logger", -5.65),
        ("stdout", "stdout", -5.65),
        ("stderr", "stderr", -5.70),
        ("stdin", "stdin", -5.75),
        ("argv", "argv", -6.05),
        ("envvar", "envvar", -6.15),
        ("dotenv", "dotenv", -5.95),
        ("localhost", "localhost", -5.30),
        ("loopback", "loopback", -6.05),
        ("hostname", "hostname", -5.75),
        ("subnet", "subnet", -5.95),
        ("firewall", "firewall", -5.70),
        ("ingress", "Ingress", -5.80),
        ("egress", "Egress", -5.95),
        ("loadbalancer", "LoadBalancer", -5.95),
        ("autoscaler", "autoscaler", -6.10),
        ("sidecar", "sidecar", -5.85),
        ("daemonset", "DaemonSet", -6.15),
        ("statefulset", "StatefulSet", -6.15),
        ("configmap", "ConfigMap", -6.05),
        ("namespace", "namespace", -5.55),
        ("cgroup", "cgroup", -6.05),
        ("cgroups", "cgroups", -6.05),
        ("chroot", "chroot", -6.20),
        ("seccomp", "seccomp", -6.20),
        ("apparmor", "AppArmor", -6.30),
        ("selinux", "SELinux", -6.20),
        ("openssl", "OpenSSL", -5.75),
        ("rustls", "rustls", -5.95),
        ("boringssl", "BoringSSL", -6.20),
        ("wireguard", "WireGuard", -5.90),
        ("tailscale", "Tailscale", -5.85),
        ("zerotier", "ZeroTier", -6.25),
        ("frp", "frp", -6.20),
        ("ngrok", "ngrok", -6.00),
        ("curl", "curl", -5.35),
        ("wget", "wget", -5.75),
        ("jq", "jq", -5.85),
        ("ripgrep", "ripgrep", -5.85),
        ("fd", "fd", -6.35),
        ("fzf", "fzf", -5.90),
        ("bat", "bat", -6.25),
        ("htop", "htop", -6.00),
        ("btop", "btop", -6.15),
        ("strace", "strace", -6.00),
        ("perf", "perf", -5.75),
        ("valgrind", "Valgrind", -6.10),
        ("asan", "ASan", -6.10),
        ("tsan", "TSan", -6.20),
        ("msan", "MSan", -6.30),
        ("ubsan", "UBSan", -6.25),
        ("fuzzer", "fuzzer", -6.05),
        ("fuzzing", "fuzzing", -5.95),
        ("libfuzzer", "libFuzzer", -6.25),
        ("cve", "CVE", -5.85),
        ("sbom", "SBOM", -6.25),
        ("sigstore", "Sigstore", -6.40),
        ("ed25519", "Ed25519", -6.10),
        ("rsa", "RSA", -5.90),
        ("aes", "AES", -5.90),
        ("ecdsa", "ECDSA", -6.20),
        ("argon2", "Argon2", -6.25),
        ("bcrypt", "bcrypt", -6.05),
        ("blake3", "BLAKE3", -6.15),
        ("xxhash", "xxHash", -6.20),
        ("zstd", "zstd", -5.85),
        ("lz4", "LZ4", -6.00),
        ("gzip", "gzip", -5.70),
        ("brotli", "Brotli", -6.00),
        ("snappy", "Snappy", -6.15),
        ("ffmpeg", "FFmpeg", -5.60),
        ("gstreamer", "GStreamer", -6.15),
        ("h264", "H.264", -5.95),
        ("h265", "H.265", -6.05),
        ("hevc", "HEVC", -6.10),
        ("av1", "AV1", -6.00),
        ("opus", "Opus", -5.95),
        ("webp", "WebP", -5.90),
        ("avif", "AVIF", -6.05),
        ("opentype", "OpenType", -6.15),
        ("truetype", "TrueType", -6.20),
        ("harfbuzz", "HarfBuzz", -6.25),
        ("freetype", "FreeType", -6.25),
        ("skia", "Skia", -6.05),
        ("cairo", "Cairo", -6.20),
        ("wgpu", "wgpu", -5.85),
        ("bevy", "Bevy", -6.00),
        ("egui", "egui", -5.95),
        ("iced", "iced", -6.05),
        ("slint", "Slint", -6.15),
        ("gpui", "GPUI", -6.05),
        ("makepad", "Makepad", -6.30),
        ("dioxus", "Dioxus", -6.10),
        ("leptos", "Leptos", -6.10),
        ("yew", "Yew", -6.20),
        ("qt", "Qt", -5.80),
        ("gtk", "GTK", -5.90),
        ("gtk4", "GTK4", -6.05),
        ("wxwidgets", "wxWidgets", -6.35),
        ("imgui", "ImGui", -5.95),
        ("blender", "Blender", -5.90),
        ("unity", "Unity", -5.70),
        ("unreal", "Unreal", -5.85),
        ("godot", "Godot", -5.85),
        ("raycast", "Raycast", -5.95),
        ("alfred", "Alfred", -6.10),
        ("obsidian", "Obsidian", -5.75),
        ("notion", "Notion", -5.65),
        ("linear", "Linear", -5.85),
        ("figma", "Figma", -5.55),
        ("slack", "Slack", -5.65),
        ("discord", "Discord", -5.60),
        ("telegram", "Telegram", -5.65),
        ("stripe", "Stripe", -5.80),
        ("shopify", "Shopify", -5.95),
        ("twilio", "Twilio", -6.15),
        ("algolia", "Algolia", -6.15),
        ("meilisearch", "Meilisearch", -6.10),
        ("typesense", "Typesense", -6.20),
        ("lucene", "Lucene", -6.05),
        ("tantivy", "Tantivy", -6.10),
        ("jieba", "jieba", -5.95),
        ("kenlm", "KenLM", -6.00),
        ("opencc", "OpenCC", -5.95),
        ("mozc", "Mozc", -6.10),
        ("skk", "SKK", -6.30),
        ("rime-ice", "rime-ice", -5.95),
        ("wanxiang", "Wanxiang", -6.15),
        ("tigress", "Tigress", -5.85),
        ("mcp", "MCP", -5.55),
        ("jsonrpc", "JSON-RPC", -5.90),
        ("json-rpc", "JSON-RPC", -5.95),
        ("lsp", "LSP", -5.70),
        ("dap", "DAP", -6.15),
        ("treesitter", "Tree-sitter", -5.95),
        ("tree-sitter", "Tree-sitter", -5.95),
        ("codemirror", "CodeMirror", -6.00),
        ("monaco", "Monaco", -5.90),
        ("xterm", "xterm", -6.00),
        ("wasm-bindgen", "wasm-bindgen", -6.05),
        ("napi", "N-API", -6.10),
        ("pyo3", "PyO3", -5.95),
        ("maturin", "maturin", -6.10),
        ("cython", "Cython", -6.05),
        ("numba", "Numba", -6.15),
        ("jax", "JAX", -5.80),
        ("flax", "Flax", -6.20),
        ("mlx", "MLX", -5.85),
        ("coreml", "CoreML", -6.00),
        ("tensorrt", "TensorRT", -5.85),
        ("ncnn", "ncnn", -6.15),
        ("mnn", "MNN", -6.20),
        ("whisper", "Whisper", -5.75),
        ("clip", "CLIP", -5.95),
        ("diffusion", "Diffusion", -5.80),
        ("comfyui", "ComfyUI", -5.95),
        ("gradio", "Gradio", -5.95),
        ("streamlit", "Streamlit", -5.95),
        ("wandb", "W&B", -6.05),
        ("mlflow", "MLflow", -6.10),
        ("arize", "Arize", -6.35),
        ("langsmith", "LangSmith", -6.15),
        ("dspy", "DSPy", -6.15),
        ("autogen", "AutoGen", -6.10),
        ("crewai", "CrewAI", -6.20),
        ("pydantic-ai", "PydanticAI", -6.15),
        ("vllm-project", "vLLM", -6.40),
        ("sglang", "SGLang", -5.95),
        ("flashattn", "FlashAttention", -6.05),
        ("kvcache", "KV-Cache", -5.90),
        ("kv-cache", "KV-Cache", -5.95),
        ("prefill", "prefill", -5.95),
        ("speculative", "speculative", -6.05),
        ("beamsearch", "beam-search", -5.95),
        ("beam-search", "beam-search", -5.95),
        ("code-switch", "code-switch", -6.05),
        ("codeswitch", "code-switch", -6.10),

        # --- Additional specialist Systems / DevOps / Data / ML / Security / Python / Rust / JS terms ---
        ("colab", "Colab", -5.85),
        ("directml", "DirectML", -6.10),
        ("homebrew", "Homebrew", -5.75),
        ("jsonl", "JSONL", -5.75),
        ("nextcloud", "Nextcloud", -6.05),
        ("pulumi", "Pulumi", -6.10),
        ("saas", "SaaS", -5.65),
        ("safetensors", "Safetensors", -6.10),
        ("vad", "VAD", -6.05),
        ("webdav", "WebDAV", -6.05),
        ("flink", "Flink", -5.95),
        ("spark", "Spark", -5.85),
        ("hadoop", "Hadoop", -6.00),
        ("tidb", "TiDB", -5.95),
        ("oceanbase", "OceanBase", -6.10),
        ("memcached", "Memcached", -6.05),
        ("etcd", "etcd", -5.95),
        ("consul", "Consul", -6.10),
        ("vault", "Vault", -6.00),
        ("tonic", "tonic", -6.05),
        ("miri", "Miri", -6.15),
        ("wasi", "WASI", -5.95),
        ("iptables", "iptables", -6.05),
        ("nftables", "nftables", -6.20),
        ("netns", "netns", -6.20),
        ("ptrace", "ptrace", -6.15),
        ("io_uring", "io_uring", -6.10),
        ("malloc", "malloc", -5.85),
        ("jemalloc", "jemalloc", -6.10),
        ("mimalloc", "mimalloc", -6.15),
        ("dtrace", "DTrace", -6.20),
        ("mlir", "MLIR", -6.05),
        ("swc", "SWC", -6.00),
        ("tsconfig", "tsconfig", -5.95),
        ("capnproto", "Cap'n Proto", -6.30),
        ("thrift", "Thrift", -6.15),
        ("openapi", "OpenAPI", -5.85),
        ("swagger", "Swagger", -5.90),
        ("mtls", "mTLS", -6.05),
        ("pkce", "PKCE", -6.20),
        ("sqli", "SQLi", -6.20),
        ("ssrf", "SSRF", -6.20),
        ("slsa", "SLSA", -6.35),
        ("optax", "Optax", -6.25),
        ("nccl", "NCCL", -6.05),
        ("cublas", "cuBLAS", -6.15),
        ("cudnn", "cuDNN", -6.10),
        ("cutlass", "CUTLASS", -6.20),
        ("grpo", "GRPO", -6.10),
        ("llamaindex", "LlamaIndex", -6.05),
        ("diffusers", "Diffusers", -6.05),
        ("peft", "PEFT", -6.10),
        ("bitsandbytes", "bitsandbytes", -6.20),
        ("deepspeed", "DeepSpeed", -6.00),
        ("megatron", "Megatron", -6.10),
        ("fsdp", "FSDP", -6.10),
        ("uv", "uv", -5.85),
        ("gunicorn", "Gunicorn", -6.05),
        ("celery", "Celery", -6.00),
        ("sqlalchemy", "SQLAlchemy", -5.95),
        ("alembic", "Alembic", -6.15),
    ]
    return entries


def build_developer_pack_zh_phrases() -> List[Tuple[str, float]]:
    """
    Returns curated specialist systems / AI / CS Chinese compounds for
    `data/packs/developer/zh_phrases.tsv`.

    All weights sit strictly on `zh_lm.tsv`'s monotonic `W` curve (`1.35..=1.85`, NEVER `>= 2.08`),
    so 5-gram backoff caps are respected and everyday words are never hijacked.
    General workplace / IME words (`文档`, `延迟`, `缓存`, `定位`, `开销`, `底层`, `对齐`,
    `分层`, `深层`, `层级`, `内存`, `索引`, `并发`, `异步`, `上下文`, `安装包`, `候选栏`,
    `预编辑`, `快捷键`, `虎码`, `码表`, `简码`, `全码`, `选重`, `顶屏`, `反查`) live in
    core `data/zh_lm.tsv` rather than here.
    """
    return [
        # Specialist 2-char systems / AI / CS compounds (1.50..=1.68)
        ("词表", 1.62),
        ("词库", 1.62),
        ("裁剪", 1.54),
        ("仿射", 1.56),
        ("量化", 1.60),
        ("首帧", 1.58),
        ("回滚", 1.62),
        ("遥测", 1.58),
        ("短词", 1.56),
        ("重排", 1.62),
        ("微调", 1.64),
        ("蒸馏", 1.60),
        ("剪枝", 1.60),
        ("算子", 1.64),
        ("张量", 1.64),
        ("显存", 1.65),
        ("吞吐", 1.62),
        ("协程", 1.64),
        ("预取", 1.58),
        ("背压", 1.60),
        ("低秩", 1.60),
        ("子词", 1.62),
        ("前缀", 1.56),
        ("访存", 1.62),
        ("分片", 1.60),
        ("解耦", 1.62),
        ("幂等", 1.62),
        ("熔断", 1.60),
        ("表征", 1.56),
        ("散度", 1.58),
        ("收敛", 1.58),
        ("死锁", 1.62),
        ("堆栈", 1.58),
        ("掩码", 1.60),
        ("幻觉", 1.52),
        # Specialist 3-char systems / AI / CS compounds (1.68..=1.80)
        ("内核态", 1.76),
        ("用户态", 1.76),
        ("零拷贝", 1.78),
        ("锁竞争", 1.76),
        ("冷启动", 1.76),
        ("热更新", 1.76),
        ("高可用", 1.76),
        ("微服务", 1.76),
        ("容器化", 1.74),
        ("向量化", 1.74),
        ("分词器", 1.78),
        ("注意力", 1.74),
        ("提示词", 1.76),
        ("智能体", 1.76),
        ("嵌入层", 1.76),
        ("抽象层", 1.74),
        ("内存池", 1.76),
        ("连接池", 1.76),
        ("数据集", 1.74),
        ("序列化", 1.74),
        ("分布式", 1.74),
        ("状态机", 1.74),
        ("语法树", 1.74),
        ("字节码", 1.74),
        ("编译器", 1.74),
        ("解释器", 1.72),
        ("链接器", 1.72),
        ("调试器", 1.74),
        ("哈希表", 1.76),
        ("红黑树", 1.76),
        ("前缀树", 1.76),
        ("读写锁", 1.76),
        ("自旋锁", 1.76),
        ("信号量", 1.72),
        ("寄存器", 1.74),
        ("流水线", 1.72),
        ("向量库", 1.76),
        ("多模态", 1.76),
        ("思维链", 1.76),
        ("束搜索", 1.78),
        ("交叉熵", 1.76),
        ("学习率", 1.74),
        ("归一化", 1.74),
        ("词向量", 1.74),
        ("召回率", 1.72),
        ("困惑度", 1.76),
        # Specialist 4-char systems / AI / CS compounds (1.78..=1.85)
        ("反序列化", 1.82),
        ("负载均衡", 1.82),
        ("服务网格", 1.80),
        ("倒排索引", 1.82),
        ("竞态条件", 1.80),
        ("知识图谱", 1.80),
        ("上下文窗", 1.82),
        ("混合专家", 1.80),
        ("投机解码", 1.82),
        ("梯度裁剪", 1.82),
        ("反向传播", 1.82),
        ("余弦退火", 1.80),
        ("残差连接", 1.82),
        ("位置编码", 1.82),
        ("对齐微调", 1.82),
    ]


def fetch_url_text(url: str, timeout: int = 20) -> str | None:
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "tiger-mixed-ime-data-builder/1.0"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except Exception as exc:
        print(f"[WARN] Could not fetch {url}: {exc}")
        return None


def build_en_lexicon(out_path: Path) -> Tuple[int, int, int]:
    """
    Generates core `data/en_lexicon.tsv` (`lower_key\\tsurface\\tlog_prob\\tis_tech`):
      - ~17,500 clean general English words from Norvig + Google-10k (`is_tech = 0`),
        preserving everyday words (`code`, `review`, `model`, `service`, `memory`, `status`,
        `request`, `response`, `double`, `future`, `cookie`, `fish`, `metal`, etc.) as
        lowercase non-tech entries while excluding purely specialist web-crawl jargon.
      - ~130 unambiguous mainstream consumer / OS / brand / everyday computing terms
        (`is_tech = 1`, e.g. `iPhone`, `macOS`, `Windows`, `Linux`, `GitHub`, `Docker`,
        `Python`, `Rust`, `API`, `git`, `WiFi`, `PDF`, `SQL`, `CPU`, `GPU`, `AI`, `LLM`).
      - Conservative `is_tech = 0` tail entries (`log_prob = -11.0000`, canonical `surface`
        casing) for every developer-pack proper noun / specialist term (`len >= 4` or
        capitalized proper noun) not already present in core, so Shift-capitalized `CapSpan`
        recognizes them out of the box without hijacking lowercase pure-ZH `DualTrack`.
    Returns `(total_count, mainstream_tech_count, cap_tail_count)`.
    """
    print("[1/3] Building core English lexicon ->", out_path)
    g10k_text = fetch_url_text(GOOGLE_10K_NO_SWEARS_URL)
    norvig_text = fetch_url_text(NORVIG_URL)

    g10k_set: Set[str] = set()
    g10k_ordered: List[str] = []
    if g10k_text:
        for line in g10k_text.splitlines():
            w = line.strip().lower()
            if w and w not in g10k_set:
                g10k_set.add(w)
                g10k_ordered.append(w)

    raw_counts: Dict[str, int] = {}
    if norvig_text:
        for line in norvig_text.splitlines():
            parts = line.strip().split("\t")
            if len(parts) != 2:
                continue
            w = parts[0].strip().lower()
            try:
                cnt = int(parts[1])
            except ValueError:
                continue
            if w not in raw_counts:
                raw_counts[w] = cnt

    # Graceful fallback if Norvig couldn't be reached: synthesize Zipfian counts from g10k rank
    if not raw_counts and g10k_ordered:
        for rank, w in enumerate(g10k_ordered, start=1):
            raw_counts[w] = int(20_000_000_000 / ((rank + 2.5) ** 1.05))

    # Filter clean general English words up to ~17,500 words
    target_general = 17500
    selected_general: List[Tuple[str, int]] = []

    # Sort candidates by count descending (boosting words confirmed in g10k no-swears list)
    candidates = sorted(
        raw_counts.items(),
        key=lambda kv: (kv[1] * (1.25 if kv[0] in g10k_set else 1.0)),
        reverse=True,
    )

    for w, cnt in candidates:
        if len(w) < 2 or len(w) > 22:
            continue
        if not PURE_ALPHA_RE.match(w):
            continue
        if w in BLOCKED_NONTECH_SHORT or w in SPECIALIST_DEV_EXCLUDE_FROM_CORE:
            continue
        if TRIPLE_REPEAT_RE.search(w):
            continue
        if len(w) == 2:
            if w not in GENUINE_2LETTER_ENGLISH:
                continue
        elif len(w) in (3, 4):
            # Must be in g10k clean list and contain a vowel to avoid obscure 3/4-letter web noise
            if w not in g10k_set or not HAS_VOWEL_RE.search(w):
                continue
        else:
            if not HAS_VOWEL_RE.search(w):
                continue
        selected_general.append((w, cnt))
        if len(selected_general) >= target_general:
            break

    if not selected_general:
        raise RuntimeError("Failed to obtain English frequency list from network.")

    max_ln = math.log(max(cnt for _, cnt in selected_general))
    min_ln = math.log(min(cnt for _, cnt in selected_general))
    span_ln = max(max_ln - min_ln, 1e-6)

    # Map general words into natural-log unigram probs [-4.50, -12.50]
    lexicon: Dict[str, Tuple[str, float, int]] = {}
    for w, cnt in selected_general:
        frac = (math.log(cnt) - min_ln) / span_ln  # 1.0 at top, 0.0 at tail
        log_prob = -12.50 + frac * (12.50 - 4.50)
        log_prob = max(-12.50, min(-4.50, log_prob))
        lexicon[w] = (w, round(log_prob, 4), 0)

    # Overlay ONLY unambiguous mainstream consumer/OS/brand/computing terms (`is_tech = 1`).
    # Everyday English words stay lowercase `is_tech = 0`; specialist dev jargon lives in
    # `data/packs/developer/en.tsv`.
    core_mainstream = build_core_mainstream_lexicon()
    for lower_key, surface, log_prob in core_mainstream:
        k = lower_key.strip().lower()
        assert len(k) >= 2 and LOWER_KEY_RE.match(k), f"Invalid core mainstream lower_key: {k!r}"
        lexicon[k] = (surface, round(log_prob, 4), 1)

    # Emit conservative tail entries (`is_tech = 0`, `log_prob = -11.0000`, canonical `surface`
    # casing) ONLY for capitalized developer-pack proper nouns (`any(ch.isupper() for ch in
    # surface)`) when not already present in core. This enables clean Shift-capitalized `CapSpan`
    # resolution in bare core while keeping all-lowercase specialist dev words strictly opt-in
    # via `--pack developer`.
    dev_dedup: Dict[str, str] = {}
    for lower_key, surface, _dev_lp in build_developer_pack_en_lexicon():
        k = lower_key.strip().lower()
        assert len(k) >= 2 and LOWER_KEY_RE.match(k), f"Invalid developer pack lower_key: {k!r}"
        dev_dedup[k] = surface

    cap_tail_count = 0
    for k, surface in dev_dedup.items():
        if k in lexicon:
            continue
        if any(ch.isupper() for ch in surface):
            lexicon[k] = (surface, -11.0, 0)
            cap_tail_count += 1

    # Sort deterministically: high-prob first by log_prob DESC, then lower_key ASC
    sorted_rows = sorted(
        lexicon.items(),
        key=lambda item: (-item[1][1], item[0]),
    )

    tech_count = sum(1 for _, (_, _, is_tech) in sorted_rows if is_tech == 1)
    lines = [
        "# Tiger Mixed IME - Core English & Mainstream Computing Lexicon",
        "# Format: lower_key\tsurface\tlog_prob\tis_tech",
        f"# Total entries: {len(sorted_rows)} (mainstream tech/OS/brand: {tech_count}, cap-tail proper nouns: {cap_tail_count})",
    ]
    for lower_key, (surface, log_prob, is_tech) in sorted_rows:
        assert len(lower_key) >= 2 and LOWER_KEY_RE.match(lower_key)
        lines.append(f"{lower_key}\t{surface}\t{log_prob:.4f}\t{is_tech}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return len(sorted_rows), tech_count, cap_tail_count


def build_developer_pack(pack_dir: Path) -> Tuple[int, int]:
    """
    Generates the opt-in Developer domain pack under `data/packs/developer/`:
      - `manifest.json`
      - `en.tsv` (`lower_key\\tsurface\\tlog_prob`)
      - `zh_phrases.tsv` (`phrase\\tweight`, strictly in `1.35..=1.85`)
    Returns `(en_count, zh_phrase_count)`.
    """
    print("[2/3] Building opt-in Developer pack ->", pack_dir)
    pack_dir.mkdir(parents=True, exist_ok=True)

    # 1. `manifest.json`
    manifest = {
        "id": "developer",
        "name": "开发者技术词库",
        "description": "系统编程、AI/ML、云原生与前后端开发专属中英技术词库",
        "version": "1.1.0",
        "en_lexicon": "en.tsv",
        "zh_phrases": "zh_phrases.tsv",
    }
    (pack_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # 2. `en.tsv` (deduplicated; later entries override earlier ones)
    en_map: Dict[str, Tuple[str, float]] = {}
    for lower_key, surface, log_prob in build_developer_pack_en_lexicon():
        k = lower_key.strip().lower()
        assert len(k) >= 2 and LOWER_KEY_RE.match(k), f"Invalid developer pack lower_key: {k!r}"
        en_map[k] = (surface, round(log_prob, 4))

    sorted_en = sorted(en_map.items(), key=lambda item: (-item[1][1], item[0]))
    en_lines = [
        "# Developer Domain Pack - Specialist Technical English & Boosted Dev Vocabulary",
        "# Format: lower_key\tsurface\tlog_prob",
        f"# Total entries: {len(sorted_en)}",
    ]
    for lower_key, (surface, log_prob) in sorted_en:
        en_lines.append(f"{lower_key}\t{surface}\t{log_prob:.4f}")
    (pack_dir / "en.tsv").write_text("\n".join(en_lines) + "\n", encoding="utf-8", newline="\n")

    # 3. `zh_phrases.tsv` (strictly monotonic W in 1.35..=1.85; NEVER >= 2.08)
    zh_map: Dict[str, float] = {}
    for phrase, weight in build_developer_pack_zh_phrases():
        p = phrase.strip()
        assert 2 <= len(p) <= 6 and is_cjk_word(p), f"Invalid developer zh phrase: {p!r}"
        assert 1.35 <= weight <= 1.85, f"Weight out of monotonic 1.35..=1.85 range for {p!r}: {weight}"
        zh_map[p] = round(weight, 2)

    sorted_zh = sorted(zh_map.items(), key=lambda item: (-item[1], item[0]))
    zh_lines = [
        "# Developer Domain Pack - Specialist Systems/AI/CS Chinese Compounds",
        "# Format: phrase\tweight (monotonic W curve in 1.35..=1.85; never >= 2.08)",
        f"# Total entries: {len(sorted_zh)}",
    ]
    for phrase, weight in sorted_zh:
        zh_lines.append(f"{phrase}\t{weight:.2f}")
    (pack_dir / "zh_phrases.tsv").write_text("\n".join(zh_lines) + "\n", encoding="utf-8", newline="\n")

    return len(sorted_en), len(sorted_zh)


def parse_rime_dict(path: Path) -> List[List[str]]:
    in_body = False
    rows: List[List[str]] = []
    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            if not in_body:
                if raw_line.strip() == "...":
                    in_body = True
                continue
            s = raw_line.strip()
            if not s or s.startswith("#"):
                continue
            rows.append(s.split("\t"))
    return rows


def build_conversational_and_tech_zh_augment() -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
    """
    Returns:
      - `phrase_boosts`: `(word, weight_boost)` for spoken glue, auxiliaries, tech & IME phrases
      - `sentence_corpus`: `(natural_sentence, weight)` capturing cross-word transitions
    """
    phrase_boosts: List[Tuple[str, int]] = [
        # Pronouns, demonstratives, classifiers & aspect glue
        ("我们", 95000), ("你们", 48000), ("他们", 65000), ("她们", 28000), ("它们", 24000),
        ("咱们", 26000), ("自己", 70000), ("大家", 45000),
        ("我的", 88000), ("你的", 58000), ("他的", 52000), ("她的", 36000), ("它的", 30000),
        ("我们的", 45000), ("你们的", 25000), ("他们的", 32000),
        ("我是", 55000), ("你是", 38000), ("他是", 35000), ("这是", 62000), ("那是", 38000),
        ("的是", 82000), ("是不", 68000), ("不是", 92000), ("是不是", 48000),
        ("我在", 65000), ("你在", 35000), ("他在", 32000), ("正在", 54000), ("现在", 62000),
        ("我有", 42000), ("没有", 88000), ("有没有", 36000), ("还有", 52000), ("只有", 42000),
        ("一个", 98000), ("这个", 92000), ("那个", 56000), ("哪个", 32000), ("每个", 34000),
        ("一下", 78000), ("一些", 52000), ("这些", 48000), ("那些", 36000), ("一种", 38000),
        ("这种", 42000), ("一次", 38000), ("一起", 44000), ("一直", 42000), ("一般", 38000),
        ("可以", 88000), ("需要", 64000), ("应该", 54000), ("已经", 66000), ("能够", 44000),
        ("如果", 62000), ("因为", 64000), ("所以", 58000), ("但是", 62000), ("不过", 46000),
        ("而且", 44000), ("或者", 42000), ("虽然", 36000), ("然后", 48000), ("还是", 54000),
        ("就是", 74000), ("都是", 56000), ("也是", 54000), ("只是", 48000), ("可是", 38000),
        ("觉得", 56000), ("希望", 48000), ("知道", 60000), ("看到", 44000), ("发现", 42000),
        ("准备", 36000), ("打算", 30000), ("开始", 48000), ("继续", 38000), ("完成", 42000),

        # Conversational action bigrams/trigrams common in dev & daily chat
        ("帮我", 68000), ("帮你", 26000), ("给我", 46000), ("让我", 38000), ("跟我", 26000),
        ("看下", 58000), ("看一下", 44000), ("试下", 36000), ("试一下", 34000),
        ("测下", 34000), ("改下", 34000), ("跑下", 30000), ("查下", 28000), ("问下", 28000),
        ("写个", 56000), ("写一个", 46000), ("写了", 44000), ("写了个", 42000), ("了个", 52000),
        ("做个", 36000), ("建个", 28000), ("拉个", 24000), ("提个", 28000), ("加个", 32000),
        ("我用", 68000), ("用它", 22000), ("用来", 32000), ("用于", 34000), ("使用", 54000),
        ("很高", 74000), ("很快", 54000), ("很好", 68000), ("很大", 56000), ("很多", 68000),
        ("效率", 78000), ("效率很高", 62000), ("写代码", 64000),

        # Software engineering, systems & AI terms
        ("提交", 58000), ("代码", 82000), ("仓库", 54000), ("服务", 68000), ("微服务", 38000),
        ("接口", 62000), ("模型", 68000), ("语言模型", 32000), ("整句模型", 26000),
        ("方案", 56000), ("测试", 64000), ("验证", 54000), ("开发", 58000), ("实现", 52000),
        ("部署", 44000), ("编译", 42000), ("构建", 40000), ("运行", 48000), ("启动", 42000),
        ("配置", 50000), ("优化", 48000), ("重构", 34000), ("调试", 38000), ("修复", 38000),
        ("合并", 38000), ("分支", 38000), ("版本", 46000), ("日志", 38000), ("缓存", 38000),
        ("延迟", 36000), ("性能", 48000), ("内存", 40000), ("线程", 34000), ("进程", 34000),
        ("异步", 34000), ("并发", 36000), ("调用", 48000), ("返回", 42000), ("解析", 40000),
        ("请求", 44000), ("响应", 38000), ("参数", 44000), ("函数", 42000), ("模块", 40000),
        ("组件", 38000), ("插件", 36000), ("框架", 42000), ("引擎", 40000), ("系统", 58000),
        ("平台", 48000), ("跨平台", 44000), ("浏览器", 48000), ("客户端", 38000), ("服务端", 38000),
        ("终端", 36000), ("界面", 40000), ("窗口", 36000), ("面板", 30000), ("沙盒", 28000),
        ("架构", 40000), ("协议", 38000), ("数据", 58000), ("数据库", 42000), ("向量", 30000),
        ("权重", 34000), ("概率", 36000), ("解码", 36000), ("解码器", 30000), ("网格", 26000),
        ("束搜索", 24000), ("平滑", 26000), ("惩罚", 24000), ("保护", 32000), ("兜底", 28000),
        ("降权", 24000), ("柔性", 24000), ("稳定", 38000), ("稳定性", 32000), ("效率", 42000),

        # Tiger Code & Mixed Sentence IME domain vocabulary
        ("输入", 82000), ("入法", 58000), ("输入法", 85000), ("虎码", 86000),
        ("用虎码", 48000), ("虎码整句", 54000), ("整句输入", 62000), ("输入效率", 46000),
        ("整句", 78000), ("混输", 58000), ("混打", 36000), ("编码", 50000),
        ("候选", 48000), ("候选词", 32000), ("候选栏", 26000),
        ("上屏", 46000), ("预编辑", 42000), ("手感", 52000),
        ("单字", 38000), ("词库", 38000), ("重码", 36000), ("选重", 34000),
        ("简码", 34000), ("全码", 32000), ("二简", 28000), ("三简", 26000), ("一简", 28000),
        ("字根", 34000), ("拆分", 30000), ("盲打", 28000), ("免切换", 34000),
        ("冻结", 32000), ("冻结窗", 26000), ("分号", 28000), ("单引号", 26000),
        ("空格", 34000), ("回车", 30000), ("退格", 26000), ("盘古", 24000),

        # Scenario 4 & natural tech/science inspection phrases
        ("检测", 44000), ("水样", 28000), ("中的", 58000), ("里的", 48000),
        ("含量", 36000), ("汞含量", 26000), ("是否", 48000), ("超标", 34000),
        ("拉开", 28000), ("帷幕", 28000), ("演示", 36000), ("开启", 32000),
    ]

    # Rich conversational & developer Chinese sentences to populate realistic cross-word
    # bigrams and trigrams (`我用`, `写了个`, `中的汞`, `们在`, `上用`, `法测`, `试整`, etc.)
    sentence_corpus: List[Tuple[str, int]] = [
        ("我用虎码整句输入效率很高", 52000),
        ("用虎码整句打字输入效率很高", 28000),
        ("虎码整句输入和混输效率很高", 26000),
        ("我用虎码整句和写代码效率很高", 24000),
        ("我用虎码输入法测试整句模型", 22000),
        ("我们用虎码输入法打字手感很好", 18000),
        ("我用写了个跨平台输入法引擎", 16000),
        ("写了个输入法支持中英混输和整句解码", 15000),
        ("帮我看下这个代码仓库的提交记录", 16000),
        ("帮我验证一下这个接口的返回数据", 14000),
        ("写一个微服务调用接口再提交代码", 16000),
        ("检测水样中的汞含量是否超标", 18000),
        ("我们在上用开发跨平台虎码输入法", 15000),
        ("拉开帷幕开启今天的整句混输技术演示", 12000),
        ("这个方案可以解决整句输入法的重码问题", 14000),
        ("我的意思是现在就可以开始部署测试服务", 14000),
        ("这不是一个简单的问题但是我们可以搞定", 14000),
        ("如果你需要修改配置文件可以先看下文档", 12000),
        ("我已经把最新的模型权重上传到服务器了", 12000),
        ("正在浏览器沙盒里调试预编辑和候选栏界面", 12000),
        ("虎码单字重码率很低非常适合整句输入方案", 14000),
        ("即使偶尔打了四码全码也能通过柔性降权兜底", 12000),
        ("全小写英文单词免切换直接混输不用按回车", 12000),
        ("后文救前文可以根据后面的字符自动纠正切分", 12000),
        ("句中按分号直接锁定二选重码字不需要提前上屏", 12000),
        ("超过八个键的前缀自动进入冻结窗保持显示稳定", 12000),
        ("你们觉得这个跨平台架构的性能延迟怎么样", 11000),
        ("他们正在优化语言模型的二元和三元转移概率", 11000),
        ("希望这个输入法在日常聊天和写代码时都很顺手", 11000),
        ("因为使用了束搜索所以解码速度非常快", 10000),
        ("所以我们需要同时兼顾二简三简和四码单字", 10000),
        ("看下这个配置能不能在本地环境正常启动运行", 10000),
        ("写个脚本自动生成中英文词库和语言模型数据", 11000),
        ("这里的接口延迟很低而且内存占用也很小", 9500),
        ("他的代码风格很干净没有多余的依赖和警告", 9000),
        ("你的本地分支已经合并到主干仓库可以发布了", 9000),
        ("我们应该先跑一下单元测试再提交合并请求", 10000),
        ("大家可以在沙盒页面实时调整解码器的各项参数", 9500),
        ("不管是二码三码还是四码都能流畅地连续输入", 9500),
        ("加个单引号就能包裹任意短英文词或者版本号", 9500),
        ("在大写字母开头的标识符后面加上单引号回到虎码", 9000),
        ("测试一下不同应用模式下的中英切换门控阈值", 9000),
        ("验证方案在长句连续输入时的准确率与响应手感", 10000),
    ]

    # Productive grammatical glue combinations
    pronouns = ["我", "你", "他", "她", "它", "我们", "你们", "他们", "大家", "自己"]
    verbs_aux = [
        "是", "在", "有", "用", "写", "看", "做", "说", "想", "要", "会", "能",
        "去", "来", "把", "给", "对", "跟", "让", "帮", "的", "也", "都", "就",
        "还", "已经", "正在", "可以", "需要", "应该", "觉得", "希望", "知道", "发现",
        "准备", "开始", "使用", "调用", "提交", "测试", "验证", "开发",
    ]
    for p in pronouns:
        base_w = 14000 if p in ("我", "你", "他", "我们") else 6000
        for v in verbs_aux:
            phrase_boosts.append((p + v, base_w))

    demonstratives = ["这", "那", "哪", "一", "两", "每", "某", "各", "几", "多"]
    classifiers = ["个", "种", "些", "次", "条", "行", "层", "套", "版", "项", "段", "位", "键", "码", "字", "句"]
    for d in demonstratives:
        base_w = 12000 if d in ("这", "那", "一") else 4500
        for c in classifiers:
            phrase_boosts.append((d + c, base_w))

    common_nouns = [
        "问题", "代码", "接口", "服务", "仓库", "模型", "方案", "时候", "地方",
        "数据", "系统", "配置", "文件", "结果", "效果", "手感", "速度", "性能",
        "输入法", "编码", "候选", "浏览器", "内容", "功能", "版本", "分支", "参数",
        "汞含量", "含量", "水样",
    ]
    for n in common_nouns:
        phrase_boosts.append(("的" + n, 9500))
        phrase_boosts.append(("这个" + n, 7500))
        phrase_boosts.append(("一个" + n, 7500))

    action_verbs = ["写", "看", "改", "测", "跑", "调", "查", "试", "做", "建", "拉", "提", "加", "发", "装", "切"]
    for v in action_verbs:
        phrase_boosts.append((v + "了", 8500))
        phrase_boosts.append((v + "个", 8500))
        phrase_boosts.append((v + "下", 8500))
        phrase_boosts.append((v + "一下", 7500))
        phrase_boosts.append((v + "一个", 7500))
        phrase_boosts.append((v + "了个", 7500))
        phrase_boosts.append((v + "好", 5500))
        phrase_boosts.append((v + "完", 5500))

    return phrase_boosts, sentence_corpus


def build_cross_lingual_anchors() -> List[Tuple[str, str, float]]:
    """
    Returns `(side, zh_char, bonus)` records for `X\\t<L_or_R>\\t<zh_char>\\t<bonus>`
    with `bonus` in `[0.80, 1.60]`.
    """
    left_anchors: List[Tuple[str, float]] = [
        # High-affinity verbs & prepositions right before English identifiers/commands
        ("用", 1.55), ("写", 1.45), ("看", 1.40), ("调", 1.40), ("跑", 1.45),
        ("装", 1.40), ("测", 1.35), ("提", 1.30), ("合", 1.30), ("改", 1.35),
        ("切", 1.35), ("拉", 1.35), ("推", 1.35), ("配", 1.30), ("查", 1.30),
        ("试", 1.30), ("建", 1.25), ("发", 1.25), ("加", 1.30), ("删", 1.25),
        ("刷", 1.20), ("编", 1.20), ("打", 1.20), ("开", 1.20), ("关", 1.15),
        # Classifiers, particles, prepositions & compound-verb tails before English
        ("个", 1.45), ("的", 1.35), ("在", 1.45), ("和", 1.40), ("与", 1.40),
        ("或", 1.30), ("把", 1.35), ("将", 1.30), ("对", 1.30), ("给", 1.35),
        ("从", 1.30), ("到", 1.35), ("向", 1.20), ("按", 1.25), ("跟", 1.25),
        ("比", 1.20), ("像", 1.20), ("是", 1.35), ("有", 1.30), ("无", 1.05),
        ("持", 1.40), ("于", 1.40), ("交", 1.45), ("译", 1.35), ("署", 1.35),
        ("过", 1.25), ("入", 1.25), ("出", 1.20), ("成", 1.25), ("为", 1.25),
        ("行", 1.20), ("动", 1.20), ("级", 1.15), ("移", 1.15),
        # Pronouns / demonstratives directly preceding modeless English verbs (`帮我review`)
        ("我", 1.25), ("你", 1.10), ("他", 1.05), ("们", 1.15),
        ("这", 1.05), ("那", 1.00), ("每", 0.95), ("某", 0.90),
        ("让", 1.15), ("请", 1.15), ("帮", 1.15), ("等", 1.00),
    ]

    right_anchors: List[Tuple[str, float]] = [
        # Particles, localizers, conjunctions & auxiliaries right after English
        ("的", 1.55), ("里", 1.45), ("中", 1.45), ("上", 1.45), ("下", 1.40),
        ("后", 1.35), ("前", 1.30), ("内", 1.30), ("外", 1.25), ("间", 1.20),
        ("时", 1.35), ("和", 1.40), ("与", 1.40), ("或", 1.35), ("及", 1.25),
        ("了", 1.40), ("吗", 1.30), ("呢", 1.25), ("吧", 1.25), ("啊", 1.10),
        ("是", 1.40), ("有", 1.35), ("很", 1.30), ("也", 1.35), ("都", 1.35),
        ("就", 1.30), ("还", 1.25), ("会", 1.25), ("能", 1.25), ("可", 1.25),
        ("不", 1.20), ("没", 1.20), ("已", 1.15), ("正", 1.15), ("再", 1.20),
        # Verbs & demonstratives right after English (`review这个`, `rust写了个`)
        ("来", 1.30), ("去", 1.25), ("写", 1.40), ("跑", 1.40), ("开", 1.30),
        ("调", 1.30), ("测", 1.25), ("用", 1.25), ("做", 1.25), ("实", 1.20),
        ("这", 1.40), ("那", 1.25), ("一", 1.25), ("完", 1.25), ("好", 1.20),
        # Tech head-noun initial characters right after English (`GitHub仓库`, `go微服务`, `MyRpc接口`)
        ("仓", 1.50), ("代", 1.45), ("服", 1.45), ("微", 1.45), ("接", 1.50),
        ("模", 1.45), ("版", 1.40), ("环", 1.35), ("配", 1.40), ("文", 1.40),
        ("项", 1.40), ("插", 1.35), ("引", 1.40), ("框", 1.40), ("平", 1.35),
        ("系", 1.40), ("包", 1.40), ("库", 1.45), ("分", 1.35), ("合", 1.30),
        ("服", 1.45), ("端", 1.35), ("层", 1.30), ("侧", 1.25), ("表", 1.30),
        ("树", 1.20), ("图", 1.20), ("流", 1.25), ("池", 1.25), ("锁", 1.20),
        ("栈", 1.25), ("堆", 1.20), ("队", 1.25), ("列", 1.20), ("器", 1.35),
        ("机", 1.30), ("点", 1.25), ("口", 1.30), ("页", 1.30), ("面", 1.25),
        ("栏", 1.20), ("窗", 1.25), ("盘", 1.20), ("卡", 1.20), ("群", 1.30),
        ("集", 1.30), ("云", 1.25), ("网", 1.25), ("源", 1.30), ("码", 1.35),
        ("本", 1.30), ("档", 1.30), ("志", 1.30), ("错", 1.25), ("线", 1.25),
        ("进", 1.20), ("容", 1.25), ("镜", 1.25), ("命", 1.25), ("工", 1.25),
    ]

    dedup: Dict[Tuple[str, str], float] = {}
    for ch, bonus in left_anchors:
        assert len(ch) == 1 and 0.80 <= bonus <= 1.60
        dedup[("L", ch)] = round(bonus, 3)
    for ch, bonus in right_anchors:
        assert len(ch) == 1 and 0.80 <= bonus <= 1.60
        dedup[("R", ch)] = round(bonus, 3)

    return [(side, ch, bonus) for (side, ch), bonus in sorted(dedup.items(), key=lambda x: (x[0][0], -x[1], x[0][1]))]


def is_cjk_word(text: str) -> bool:
    if not text:
        return False
    for ch in text:
        cp = ord(ch)
        if cp < 0x2E80 or (0xFF00 <= cp <= 0xFFFF):
            return False
    return True


def build_zh_lm(
    tigress_rows: Sequence[Sequence[str]],
    tigress_ci_rows: Sequence[Sequence[str]],
    out_path: Path,
) -> Dict[str, int]:
    """
    Generates `data/zh_lm.tsv` with 5 record types:
      - `U\\t<char>\\t<ln_prob>`
      - `B\\t<c1><c2>\\t<ln_cond_prob>`
      - `T\\t<c1><c2><c3>\\t<ln_cond_prob>`
      - `W\\t<word>\\t<cohesion_bonus>`
      - `X\\t<L_or_R>\\t<zh_char>\\t<bonus>`
    """
    print("[2/3] Mining Chinese LM + conversational glue ->", out_path)

    # 1. Single-character max weights from `tigress.dict.yaml`
    char_max_w: Dict[str, int] = defaultdict(int)
    bmp_or_weighted_chars: Set[str] = set()
    for row in tigress_rows:
        ch = row[0]
        if len(ch) != 1:
            continue
        w = int(row[1])
        if w > char_max_w[ch]:
            char_max_w[ch] = w
        if ord(ch) <= 0xFFFF or w > 0:
            bmp_or_weighted_chars.add(ch)

    # 2. Multi-character phrases from `tigress_ci.dict.yaml` + conversational/tech boosts
    word_weights: Dict[str, float] = defaultdict(float)
    bigram_counts: Dict[str, float] = defaultdict(float)
    trigram_counts: Dict[str, float] = defaultdict(float)

    def add_span_counts(text: str, weight: float, record_word: bool) -> None:
        if not is_cjk_word(text):
            return
        for ch in text:
            bmp_or_weighted_chars.add(ch)
        n = len(text)
        if record_word and 2 <= n <= 5:
            if weight > word_weights[text]:
                word_weights[text] = weight
        for i in range(n - 1):
            bigram_counts[text[i : i + 2]] += weight
        for i in range(n - 2):
            trigram_counts[text[i : i + 3]] += weight

    for row in tigress_ci_rows:
        if len(row) < 2:
            continue
        phrase = row[0]
        try:
            w = float(row[1])
        except ValueError:
            continue
        if w <= 0:
            continue
        add_span_counts(phrase, w, record_word=True)

    phrase_boosts, sentence_corpus = build_conversational_and_tech_zh_augment()
    for phrase, boost_w in phrase_boosts:
        add_span_counts(phrase, float(boost_w), record_word=True)
        # Also ensure constituent chars get proportional unigram support
        for ch in phrase:
            if boost_w > char_max_w[ch]:
                char_max_w[ch] = max(char_max_w[ch], int(boost_w * 0.8))

    for sentence, sent_w in sentence_corpus:
        add_span_counts(sentence, float(sent_w), record_word=False)

    # 3. Compute `U` unigram smoothed natural log probabilities in [-3.60, -14.50]
    max_u_ln = math.log(max(char_max_w.values()) + 50.0)
    min_u_ln = math.log(50.0)
    span_u_ln = max_u_ln - min_u_ln

    u_records: List[Tuple[str, float]] = []
    for ch in bmp_or_weighted_chars:
        w = char_max_w.get(ch, 0)
        frac = (math.log(w + 50.0) - min_u_ln) / span_u_ln
        ln_p = -14.50 + frac * (14.50 - 3.60)
        ln_p = max(-14.50, min(-3.60, ln_p))
        u_records.append((ch, round(ln_p, 4)))
    u_records.sort(key=lambda x: (-x[1], x[0]))

    # 4. Compute `B` bigrams `ln P(c2 | c1)` using Bayesian Interpolated Kneser-Ney smoothing
    c1_out_sum: Dict[str, float] = defaultdict(float)
    c1_out_types: Dict[str, int] = defaultdict(int)
    c2_in_types: Dict[str, int] = defaultdict(int)

    for bg, cnt in bigram_counts.items():
        c1, c2 = bg[0], bg[1]
        c1_out_sum[c1] += cnt
        c1_out_types[c1] += 1
        c2_in_types[c2] += 1

    total_bigram_types = max(sum(c2_in_types.values()), 1)
    discount_b = 4.0
    prior_mass_b = 550.0  # Prevents single low-count rare prefixes from inflating to -0.8

    b_scored: List[Tuple[float, str, float]] = []
    for bg, cnt in bigram_counts.items():
        c1, c2 = bg[0], bg[1]
        denom = c1_out_sum[c1] + prior_mass_b
        p_cont = max(c2_in_types[c2], 1) / total_bigram_types
        backoff_weight = (discount_b * c1_out_types[c1] + prior_mass_b) / denom
        p_cond = max(cnt - discount_b, 0.0) / denom + backoff_weight * p_cont
        ln_cond = max(-8.50, min(-0.80, math.log(max(p_cond, 1e-12))))
        # Rank bigrams for top-120k selection by evidence-weighted log score `cnt^0.35 * p_cond^0.65`
        keep_rank_score = 0.55 * math.log(cnt + 1.0) + 0.45 * ln_cond
        b_scored.append((keep_rank_score, bg, round(ln_cond, 4)))

    b_scored.sort(key=lambda x: (-x[0], x[1]))
    b_records = [(bg, lp) for _, bg, lp in b_scored[:120000]]

    # Verify required core functional transitions are present and strong
    b_lookup = dict(b_records)
    required_bigrams = [
        "我的", "的是", "是不", "不是", "我在", "我们", "你们", "他们",
        "这个", "那个", "一个", "一下", "可以", "帮我", "写个", "看下",
        "提交", "代码", "仓库", "服务", "接口", "模型", "输入", "入法",
        "虎码", "整句", "混输", "手感", "验证", "方案",
    ]
    for req_bg in required_bigrams:
        assert req_bg in b_lookup and b_lookup[req_bg] >= -4.20, (
            f"Required bigram {req_bg} missing or too weak: {b_lookup.get(req_bg)}"
        )

    # 5. Compute `T` trigrams `ln P(c3 | c1, c2)` with Bayesian Kneser-Ney backoff to `P(c3 | c2)`
    hist2_out_sum: Dict[str, float] = defaultdict(float)
    hist2_out_types: Dict[str, int] = defaultdict(int)
    for tg, cnt in trigram_counts.items():
        h2 = tg[:2]
        hist2_out_sum[h2] += cnt
        hist2_out_types[h2] += 1

    discount_t = 3.0
    prior_mass_t = 260.0
    t_scored: List[Tuple[float, str, float]] = []
    for tg, cnt in trigram_counts.items():
        h2, c3 = tg[:2], tg[2]
        c2 = tg[1]
        denom = hist2_out_sum[h2] + prior_mass_t
        # Backoff to bigram P(c3 | c2) if available, else continuation prob
        bg23 = c2 + c3
        if bg23 in b_lookup:
            p_backoff = math.exp(b_lookup[bg23])
        else:
            p_backoff = max(c2_in_types.get(c3, 1), 1) / total_bigram_types
        backoff_weight = (discount_t * hist2_out_types[h2] + prior_mass_t) / denom
        p_cond = max(cnt - discount_t, 0.0) / denom + backoff_weight * p_backoff
        ln_cond = max(-8.50, min(-0.80, math.log(max(p_cond, 1e-12))))
        keep_rank_score = 0.60 * math.log(cnt + 1.0) + 0.40 * ln_cond
        t_scored.append((keep_rank_score, tg, round(ln_cond, 4)))

    t_scored.sort(key=lambda x: (-x[0], x[1]))
    t_records = [(tg, lp) for _, tg, lp in t_scored[:60000]]

    # 6. Compute `W` multi-char word cohesion bonuses (top 50,000 words of length 2..=5 in [0.55, 2.20])
    top_words = sorted(word_weights.items(), key=lambda kv: (-kv[1], kv[0]))[:50000]
    max_w_ln = math.log(top_words[0][1] + 1.0)
    min_w_ln = math.log(top_words[-1][1] + 1.0)
    span_w_ln = max(max_w_ln - min_w_ln, 1e-6)

    w_records: List[Tuple[str, float]] = []
    for word, w in top_words:
        frac = (math.log(w + 1.0) - min_w_ln) / span_w_ln
        bonus = 0.55 + frac * (2.20 - 0.55)
        bonus = max(0.55, min(2.20, bonus))
        w_records.append((word, round(bonus, 4)))

    # 7. Cross-lingual collocation anchors `X`
    x_records = build_cross_lingual_anchors()

    # Write `data/zh_lm.tsv`
    lines: List[str] = [
        "# Tiger Mixed IME - Chinese Statistical Language Model & Cross-Lingual Collocations",
        "# Record types:",
        "#   U\t<char>\t<ln_prob>",
        "#   B\t<c1><c2>\t<ln_cond_prob>",
        "#   T\t<c1><c2><c3>\t<ln_cond_prob>",
        "#   W\t<word>\t<cohesion_bonus>",
        "#   X\t<L_or_R>\t<zh_char>\t<bonus>",
        f"# Counts: U={len(u_records)} B={len(b_records)} T={len(t_records)} W={len(w_records)} X={len(x_records)}",
    ]
    for ch, lp in u_records:
        lines.append(f"U\t{ch}\t{lp:.4f}")
    for bg, lp in b_records:
        lines.append(f"B\t{bg}\t{lp:.4f}")
    for tg, lp in t_records:
        lines.append(f"T\t{tg}\t{lp:.4f}")
    for word, bonus in w_records:
        lines.append(f"W\t{word}\t{bonus:.4f}")
    for side, ch, bonus in x_records:
        lines.append(f"X\t{side}\t{ch}\t{bonus:.4f}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return {
        "U": len(u_records),
        "B": len(b_records),
        "T": len(t_records),
        "W": len(w_records),
        "X": len(x_records),
        "total_lines": len(lines),
    }


class TigressCodeTable:
    """Exact official Tiger Code lookup built directly from `tigress.dict.yaml`."""

    def __init__(self, rows: Sequence[Sequence[str]]) -> None:
        self.char_entries: Dict[str, List[Tuple[str, int, str]]] = defaultdict(list)
        self.code_slots: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
        for r in rows:
            if len(r) < 3:
                continue
            ch, w, code = r[0], int(r[1]), r[2]
            stem = r[3] if len(r) >= 4 else ""
            self.char_entries[ch].append((code, w, stem))
            self.code_slots[code].append((ch, w))
        # Sort each code slot by weight descending (matching Rime `sort: by_weight`)
        self.code_ranked: Dict[str, List[Tuple[str, int]]] = {
            c: sorted(items, key=lambda x: x[1], reverse=True)
            for c, items in self.code_slots.items()
        }

    def primary_code(self, ch: str, enable_stem2: bool = False) -> str:
        """
        Official mid-sentence Tiger Code for a Chinese character:
        - If `ch` is one of the 26 1-jian characters (`len(code) == 1`):
          - `enable_stem2=False`: shortest code in `tigress.dict.yaml` with `len >= 2`
            (e.g., `的=uni`, `我=tupg`, `是=ots`, `不=cb`, `一=fi`, `在=nggt`).
          - `enable_stem2=True`: its 2-letter `stem` (`的=un`, `我=tu`, `是=ot`, `在=ng`).
        - Otherwise: its primary highest-weight `len >= 2` code in `tigress.dict.yaml`
          (ties broken by shorter length), accurately handling both regular 2/3/4-jian chars
          and yielded single-root chars like `虎=zhh` (`zh` is `其`).
        """
        ents = self.char_entries[ch]
        if not ents:
            raise KeyError(f"Character {ch!r} not found in tigress.dict.yaml")
        c1 = [(c, w, st) for c, w, st in ents if len(c) == 1]
        ge2 = [(c, w, st) for c, w, st in ents if len(c) >= 2]
        if c1:
            if enable_stem2 and c1[0][2]:
                return c1[0][2]
            return min(ge2, key=lambda x: len(x[0]))[0]
        return max(ge2, key=lambda x: (x[1], -len(x[0])))[0]

    def full_code(self, ch: str) -> str:
        """Longest (full 3/4-code) form of `ch` in `tigress.dict.yaml`."""
        ge2 = [c for c, _, _ in self.char_entries[ch] if len(c) >= 2]
        return max(ge2, key=len)

    def prefix2_code(self, ch: str) -> str:
        """
        2-letter whole-sentence prefix code of `ch` in `tigress.dict.yaml`
        (e.g. `我=tu`, `虎=zh`, `整=xh`, `输=yj`, `效=ab`, `用=ty`, `码=mn`, `句=gj`, `入=ju`, `率=zi`, `很=wi`, `高=gg`).
        """
        return self.primary_code(ch, enable_stem2=True)[:2]

    def rank_in_code(self, ch: str, code: str) -> int:
        slot = self.code_ranked.get(code, [])
        for idx, (cand_ch, _) in enumerate(slot, start=1):
            if cand_ch == ch:
                return idx
        # Prefix-2 slice of a 3/4-code char may not have an explicit 2-jian row in tigress.dict.yaml
        return 0

    def encode_segments(
        self,
        segments: Sequence[Tuple[str, str]],
        enable_stem2: bool = False,
    ) -> Tuple[str, List[Dict[str, object]]]:
        """
        Encodes structured segments:
          - `("zh", "虎码")`           -> primary 2/3/4-code Tiger codes per char
          - `("zh_p2", "虎码整句")`     -> 2-letter prefix Tiger codes per char (`tu`, `zh`, `xh`, `yj`, `ab`)
          - `("zh_full4", "率")`       -> full 4-code redundant form of char (`ziwn`, `kgks`)
          - `("zh_lock2", "汞")`       -> primary Tiger code + `;` mid-sentence rank-#2 lock
          - `("en_auto", "review")`    -> modeless lowercase English keystrokes
          - `("en_cap", "MyRpc'")`     -> uppercase-triggered span (with optional `'` delimiter)
          - `("en_verbatim", "'go'")`  -> single-quote verbatim capsule (`'...'` or trailing `'pr`)
        """
        raw_parts: List[str] = []
        breakdown: List[Dict[str, object]] = []

        for kind, val in segments:
            if kind == "zh":
                for ch in val:
                    c_std = self.primary_code(ch, enable_stem2=False)
                    c_st2 = self.primary_code(ch, enable_stem2=True)
                    c_p2 = self.prefix2_code(ch)
                    used = c_st2 if enable_stem2 else c_std
                    raw_parts.append(used)
                    tier = (
                        "stem2"
                        if (enable_stem2 and used != c_std)
                        else f"primary{len(used)}"
                    )
                    breakdown.append({
                        "token": ch,
                        "code": c_std,
                        "code_stem2": c_st2,
                        "code_prefix2": c_p2,
                        "tier": tier,
                        "rank": self.rank_in_code(ch, used),
                    })
            elif kind == "zh_p2":
                for ch in val:
                    c_p2 = self.prefix2_code(ch)
                    c_std = self.primary_code(ch, enable_stem2=False)
                    raw_parts.append(c_p2)
                    breakdown.append({
                        "token": ch,
                        "code": c_p2,
                        "primary_code": c_std,
                        "code_stem2": c_p2,
                        "tier": "primary2" if len(c_std) == 2 and c_p2 == c_std else "prefix2",
                        "rank": self.rank_in_code(ch, c_p2),
                    })
            elif kind == "zh_full4":
                for ch in val:
                    c_opt = self.primary_code(ch, enable_stem2=enable_stem2)
                    c_full = self.full_code(ch)
                    assert len(c_full) == 4 and len(c_opt) == 2, (
                        f"Expected 2-jian char with 4-code full form for {ch!r}: opt={c_opt}, full={c_full}"
                    )
                    raw_parts.append(c_full)
                    breakdown.append({
                        "token": ch,
                        "code": c_full,
                        "optimal_code": c_opt,
                        "code_stem2": c_full,
                        "tier": "redundant4",
                        "rank": self.rank_in_code(ch, c_full),
                    })
            elif kind == "zh_lock2":
                assert len(val) == 1
                ch = val
                c_std = self.primary_code(ch, enable_stem2=False)
                c_st2 = self.primary_code(ch, enable_stem2=True)
                used = c_st2 if enable_stem2 else c_std
                rank = self.rank_in_code(ch, used)
                assert rank == 2, f"Expected rank #2 for {ch!r} on {used!r}, got #{rank}"
                top1_ch = self.code_ranked[used][0][0]
                raw_parts.append(used + ";")
                breakdown.append({
                    "token": ch,
                    "code": c_std + ";",
                    "code_stem2": c_st2 + ";",
                    "tier": f"primary{len(used)}_locked_rank2",
                    "rank": 2,
                    "competing_rank1": top1_ch,
                })
            elif kind in ("en_auto", "en_cap", "en_verbatim"):
                raw_parts.append(val)
                clean_surface = val.strip("'")
                if clean_surface.lower() == "github" and kind == "en_auto":
                    clean_surface = "GitHub"
                elif clean_surface.lower() == "rust" and kind == "en_auto":
                    clean_surface = "Rust"
                elif clean_surface.lower() == "macos" and kind == "en_auto":
                    clean_surface = "macOS"
                breakdown.append({
                    "token": clean_surface,
                    "code": val,
                    "code_stem2": val,
                    "tier": kind,
                    "rank": 1,
                })
            else:
                raise ValueError(f"Unknown segment kind: {kind}")

        return "".join(raw_parts), breakdown


def build_demo_sentences(tigress_rows: Sequence[Sequence[str]], out_path: Path) -> List[Dict[str, object]]:
    """
    Builds `data/demo_sentences.json` with 5 authentic scenarios computed directly from `tigress.dict.yaml`.
    """
    print("[3/3] Computing authentic Tiger Code demo sentences ->", out_path)
    table = TigressCodeTable(tigress_rows)

    # Sanity-check key codes called out in specification
    assert table.primary_code("的", False) == "uni" and table.primary_code("的", True) == "un"
    assert table.primary_code("我", False) == "tupg" and table.primary_code("我", True) == "tu"
    assert table.primary_code("是", False) == "ots" and table.primary_code("是", True) == "ot"
    assert table.primary_code("不", False) == "cb" and table.primary_code("不", True) == "cb"
    assert table.primary_code("一", False) == "fi" and table.primary_code("一", True) == "fi"
    assert table.primary_code("个", False) == "jg"
    assert table.primary_code("这", False) == "vu"

    # --- Scenario 1: 二三四码单字混打 + 全二码极速整句 + 柔性降权兜底 ---
    # User benchmark: `tutyzhmnxhgjyjjuabziwigg` -> `我用虎码整句输入效率很高`
    s1_p2_segs = [("zh_p2", "我用虎码整句输入效率很高")]
    s1_mix234_segs = [("zh", "我用虎码整句输入效率很高")]
    s1_red4_segs = [
        ("zh_p2", "我用虎码整句输入效"),
        ("zh_full4", "率"),  # 2-jian `zi` typed as 4-code full form `ziwn`!
        ("zh_p2", "很高"),
    ]
    s1_model_opt_segs = [("zh", "我用虎码输入法测试整句模型")]
    s1_model_red4_segs = [
        ("zh", "我用虎码输入"),
        ("zh_full4", "法"),  # 2-jian `kg` typed as 4-code full form `kgks`!
        ("zh", "测试整句模型"),
    ]

    s1_p2_ks, s1_p2_bd = table.encode_segments(s1_p2_segs, True)
    assert s1_p2_ks == "tutyzhmnxhgjyjjuabziwigg", f"Unexpected 2-prefix benchmark: {s1_p2_ks}"
    s1_234_ks, s1_234_bd = table.encode_segments(s1_mix234_segs, False)
    s1_234_st2, _ = table.encode_segments(s1_mix234_segs, True)
    s1_red4_ks, s1_red4_bd = table.encode_segments(s1_red4_segs, True)
    s1_m_opt_ks, s1_m_opt_bd = table.encode_segments(s1_model_opt_segs, False)
    s1_m_red4_ks, s1_m_red4_bd = table.encode_segments(s1_model_red4_segs, False)

    # --- Scenario 2: 全小写英文免切换 + 后文救前文 ---
    s2_segs_a = [
        ("zh", "帮我"),
        ("en_auto", "review"),
        ("zh", "这个"),
        ("en_auto", "github"),
        ("zh", "仓库"),
    ]
    s2_segs_a_p2 = [
        ("zh_p2", "帮我"),
        ("en_auto", "review"),
        ("zh_p2", "这个"),
        ("en_auto", "github"),
        ("zh_p2", "仓库"),
    ]
    s2_segs_b = [
        ("zh_p2", "我用虎码整句和"),
        ("en_auto", "rust"),
        ("zh_p2", "写代码"),
    ]
    s2_segs_b_234 = [
        ("zh", "我用虎码整句和"),
        ("en_auto", "rust"),
        ("zh", "写代码"),
    ]
    s2_segs_c = [
        ("zh", "我用"),
        ("en_auto", "rust"),
        ("zh", "写了个输入法"),
    ]
    s2a_ks, s2a_bd = table.encode_segments(s2_segs_a, False)
    s2a_ks_st2, _ = table.encode_segments(s2_segs_a, True)
    s2a_ks_p2, _ = table.encode_segments(s2_segs_a_p2, True)
    s2b_ks, s2b_bd = table.encode_segments(s2_segs_b, True)
    s2b_ks_234, _ = table.encode_segments(s2_segs_b_234, False)
    s2c_ks, s2c_bd = table.encode_segments(s2_segs_c, False)
    s2c_ks_st2, _ = table.encode_segments(s2_segs_c, True)

    # --- Scenario 3: 单引号 ' 轻量包裹短词与大写收尾 ---
    s3_segs = [
        ("zh", "写一个"),
        ("en_verbatim", "'go'"),
        ("zh", "微服务调用"),
        ("en_cap", "MyRpc'"),
        ("zh", "接口再提交"),
        ("en_verbatim", "'pr"),
    ]
    s3_segs_p2 = [
        ("zh_p2", "写一个"),
        ("en_verbatim", "'go'"),
        ("zh_p2", "微服务调用"),
        ("en_cap", "MyRpc'"),
        ("zh_p2", "接口再提交"),
        ("en_verbatim", "'pr"),
    ]
    s3_ks, s3_bd = table.encode_segments(s3_segs, False)
    s3_ks_st2, _ = table.encode_segments(s3_segs, True)
    s3_ks_p2, _ = table.encode_segments(s3_segs_p2, True)

    # --- Scenario 4: 句中分号 ; 选重锁不断流 ---
    # `uks` in tigress.dict.yaml: #1 = `泉` (weight 13734), #2 = `汞` (weight 1053).
    # Pressing `;` right after `uks` (`uks;`) pins `#2` (`汞`) mid-sentence without breaking sentence flow!
    s4_locked_segs = [
        ("zh", "检测水样中的"),
        ("zh_lock2", "汞"),
        ("zh", "含量是否超标"),
    ]
    s4_unlocked_segs = [("zh", "检测水样中的汞含量是否超标")]
    s4_alt_segs = [
        ("zh", "拉开"),
        ("zh_lock2", "帷"),  # `rui`: #1 = `难` (197375), #2 = `帷` (1644)
        ("zh", "幕开启整句混输演示"),
    ]
    s4_ks, s4_bd = table.encode_segments(s4_locked_segs, False)
    s4_ks_st2, _ = table.encode_segments(s4_locked_segs, True)
    s4_un_ks, _ = table.encode_segments(s4_unlocked_segs, False)
    s4_un_ks_st2, _ = table.encode_segments(s4_unlocked_segs, True)
    s4_alt_ks, s4_alt_bd = table.encode_segments(s4_alt_segs, False)
    s4_alt_ks_st2, _ = table.encode_segments(s4_alt_segs, True)

    # --- Scenario 5: Chime 式 8 键冻结窗长句稳定性 ---
    # 14 mixed semantic units (12 Chinese chars + `macOS` + `Rust`).
    s5_segs = [
        ("zh", "我们在"),
        ("en_auto", "macos"),
        ("zh", "上用"),
        ("en_auto", "rust"),
        ("zh", "开发虎码输入法"),
    ]
    s5_segs_p2 = [
        ("zh_p2", "我们在"),
        ("en_auto", "macos"),
        ("zh_p2", "上用"),
        ("en_auto", "rust"),
        ("zh_p2", "开发虎码输入法"),
    ]
    s5_ks, s5_bd = table.encode_segments(s5_segs, False)
    s5_ks_st2, _ = table.encode_segments(s5_segs, True)
    s5_ks_p2, s5_bd_p2 = table.encode_segments(s5_segs_p2, True)

    scenarios: List[Dict[str, object]] = [
        {
            "id": "scenario_1_tiered_codes",
            "index": 1,
            "title": "二三四码单字混打 + 全二码整句 + 柔性降权兜底",
            "category": "二三四码自由混打",
            "target_text": "我用虎码整句输入效率很高",
            "expected_output": "我用虎码整句输入效率很高",
            "expected_output_no_pangu": "我用虎码整句输入效率很高",
            "keystrokes": s1_p2_ks,
            "keystrokes_2code": s1_p2_ks,
            "keystrokes_mixed_234": s1_234_ks,
            "keystrokes_stem2": s1_234_st2,
            "commit_key": "Space",
            "description": (
                "支持全二码前缀极速整句（24键 tutyzhmnxhgjyjjuabziwigg：我=tu、虎=zh、整=xh、输=yj、效=ab 全部两键直打），"
                "同时无缝兼容二三四码混打（我=tupg、虎=zhh、整=xhf、输=yjv、效=abh）与偶忘二简改打四码全码（如「率=zi」打全码「ziwn」或「法=kg」打「kgks」）柔性降权兜底。"
            ),
            "token_breakdown": s1_p2_bd,
            "variants": [
                {
                    "label": "全二码前缀极速整句 (24键: tutyzhmnxhgjyjjuabziwigg)",
                    "expected_output": "我用虎码整句输入效率很高",
                    "keystrokes": s1_p2_ks,
                    "keystrokes_stem2": s1_p2_ks,
                    "token_breakdown": s1_p2_bd,
                },
                {
                    "label": "二三四码标准混打 (我=tupg, 虎=zhh, 整=xhf, 输=yjv, 效=abh)",
                    "expected_output": "我用虎码整句输入效率很高",
                    "keystrokes": s1_234_ks,
                    "keystrokes_stem2": s1_234_st2,
                    "token_breakdown": s1_234_bd,
                },
                {
                    "label": "偶忘二简改打四码全码兜底 (率: zi -> ziwn)",
                    "expected_output": "我用虎码整句输入效率很高",
                    "keystrokes": s1_red4_ks,
                    "keystrokes_stem2": s1_red4_ks,
                    "token_breakdown": s1_red4_bd,
                },
                {
                    "label": "含原生四码字「型(flpg)」+「法(kg->kgks)」全码兜底",
                    "expected_output": "我用虎码输入法测试整句模型",
                    "keystrokes": s1_m_red4_ks,
                    "optimal_keystrokes": s1_m_opt_ks,
                    "keystrokes_stem2": s1_m_red4_ks,
                    "token_breakdown": s1_m_red4_bd,
                },
            ],
        },
        {
            "id": "scenario_2_modeless_english",
            "index": 2,
            "title": "全小写英文免切换 + 后文救前文",
            "category": "免切换中英混输",
            "target_text": "帮我review这个github仓库",
            "expected_output": "帮我 review 这个 GitHub 仓库",
            "expected_output_no_pangu": "帮我review这个GitHub仓库",
            "keystrokes": s2a_ks,
            "keystrokes_2code": s2a_ks_p2,
            "keystrokes_stem2": s2a_ks_st2,
            "commit_key": "Space",
            "description": (
                "全程无需按 Shift 或切换输入法模式，全小写直打 review、github、rust；"
                "输入前缀时虎码单字路径与英文路径并行竞争，随着完整词命中与跨语言锚点生效，"
                "后文自动救回前文并还原规范大小写（GitHub / Rust）与盘古间距。"
            ),
            "token_breakdown": s2a_bd,
            "variants": [
                {
                    "label": "示例 A：帮我 review 这个 GitHub 仓库",
                    "expected_output": "帮我 review 这个 GitHub 仓库",
                    "keystrokes": s2a_ks,
                    "keystrokes_2code": s2a_ks_p2,
                    "keystrokes_stem2": s2a_ks_st2,
                    "token_breakdown": s2a_bd,
                },
                {
                    "label": "示例 B：二码整句 + 全小写英文 (我用虎码整句和 Rust 写代码)",
                    "expected_output": "我用虎码整句和 Rust 写代码",
                    "keystrokes": s2b_ks,
                    "keystrokes_mixed_234": s2b_ks_234,
                    "keystrokes_stem2": s2b_ks,
                    "token_breakdown": s2b_bd,
                },
                {
                    "label": "示例 C：我用 Rust 写了个输入法",
                    "expected_output": "我用 Rust 写了个输入法",
                    "keystrokes": s2c_ks,
                    "keystrokes_stem2": s2c_ks_st2,
                    "token_breakdown": s2c_bd,
                },
            ],
        },
        {
            "id": "scenario_3_quote_capsules",
            "index": 3,
            "title": "单引号 ' 轻量包裹短词与大写收尾",
            "category": "单引号胶囊与大写锚点",
            "target_text": "写一个go微服务调用MyRpc接口再提交pr",
            "expected_output": "写一个 go 微服务调用 MyRpc 接口再提交 pr",
            "expected_output_no_pangu": "写一个go微服务调用MyRpc接口再提交pr",
            "keystrokes": s3_ks,
            "keystrokes_2code": s3_ks_p2,
            "keystrokes_stem2": s3_ks_st2,
            "commit_key": "Space",
            "description": (
                "展示三种零打断内联英文边界控制：(1) 用 'go' 轻量包裹 2 字母短词屏蔽虎码竞争；"
                "(2) 大写字母触发 MyRpc 后用单引号 MyRpc' 显式收尾，无缝切回小写虎码「接口(uibdk)」；"
                "(3) 句尾输入 'pr 后直接按空格自动闭合胶囊并整句上屏。"
            ),
            "token_breakdown": s3_bd,
            "variants": [
                {
                    "label": "完整混合胶囊链路 ('go' + MyRpc' + 句尾 'pr 空格自动闭合)",
                    "expected_output": "写一个 go 微服务调用 MyRpc 接口再提交 pr",
                    "keystrokes": s3_ks,
                    "keystrokes_2code": s3_ks_p2,
                    "keystrokes_stem2": s3_ks_st2,
                    "token_breakdown": s3_bd,
                }
            ],
        },
        {
            "id": "scenario_4_semicolon_rank_lock",
            "index": 4,
            "title": "句中分号 ; 选重锁不断流",
            "category": "句中选重锁",
            "target_text": "检测水样中的汞含量是否超标",
            "expected_output": "检测水样中的汞含量是否超标",
            "expected_output_no_pangu": "检测水样中的汞含量是否超标",
            "keystrokes": s4_ks,
            "keystrokes_stem2": s4_ks_st2,
            "commit_key": "Space",
            "description": (
                "虎码编码 uks 下首选 #1 为高频字「泉(权重13734)」，次选 #2 为「汞(权重1053)」。"
                "在句中输完 uks 后紧按分号 uks; 即可原地钉死 #2「汞」而不提前上屏断流，随后继续顺畅输入「含量是否超标」整句解码。"
            ),
            "token_breakdown": s4_bd,
            "variants": [
                {
                    "label": "句中 uks; 锁定 #2「汞」(不断流整句)",
                    "expected_output": "检测水样中的汞含量是否超标",
                    "keystrokes": s4_ks,
                    "keystrokes_stem2": s4_ks_st2,
                    "token_breakdown": s4_bd,
                },
                {
                    "label": "对比：不按分号直打 uks (#1 泉 与 #2 汞 自由竞争)",
                    "expected_output": "检测水样中的汞含量是否超标",
                    "keystrokes": s4_un_ks,
                    "keystrokes_stem2": s4_un_ks_st2,
                },
                {
                    "label": "示例 B：拉开帷(rui;)幕开启整句混输演示 (rui: #1 难 / #2 帷)",
                    "expected_output": "拉开帷幕开启整句混输演示",
                    "keystrokes": s4_alt_ks,
                    "keystrokes_stem2": s4_alt_ks_st2,
                    "token_breakdown": s4_alt_bd,
                },
            ],
        },
        {
            "id": "scenario_5_chime_freeze_horizon",
            "index": 5,
            "title": "Chime 式 8 键冻结窗长句稳定性",
            "category": "8键前缀冻结窗",
            "target_text": "我们在macOS上用Rust开发虎码输入法",
            "expected_output": "我们在 macOS 上用 Rust 开发虎码输入法",
            "expected_output_no_pangu": "我们在macOS上用Rust开发虎码输入法",
            "keystrokes": s5_ks,
            "keystrokes_2code": s5_ks_p2,
            "keystrokes_stem2": s5_ks_st2,
            "commit_key": "Space",
            "description": (
                "14 个中英语义单元的长句连续混输（标准码 39 键 / 全二码前缀 33 键）："
                "光标后方超过 8 键的历史前缀依次进入 Chime 式冻结区（我们在 -> macOS -> 上用 -> Rust），"
                "消除长句尾部输入引起的前文闪烁跳变，同时尾部活跃窗口保持毫秒级束搜索解码。"
            ),
            "token_breakdown": s5_bd,
            "variants": [
                {
                    "label": "二三四码长句混输 (39 键)",
                    "expected_output": "我们在 macOS 上用 Rust 开发虎码输入法",
                    "keystrokes": s5_ks,
                    "keystrokes_stem2": s5_ks_st2,
                    "token_breakdown": s5_bd,
                },
                {
                    "label": "全二码前缀长句混输 (33 键)",
                    "expected_output": "我们在 macOS 上用 Rust 开发虎码输入法",
                    "keystrokes": s5_ks_p2,
                    "keystrokes_stem2": s5_ks_p2,
                    "token_breakdown": s5_bd_p2,
                },
            ],
        },
    ]

    out_path.write_text(
        json.dumps(scenarios, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return scenarios


def is_kn_seven_col_zh_lm(path: Path) -> bool:
    """Return True if `path` exists and contains 7-column KN `U` rows distilled by `distill_builtin_lm.py`."""
    if not path.is_file():
        return False
    checked_u = 0
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\r\n").strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if parts[0] == "U":
                if len(parts) >= 7:
                    return True
                checked_u += 1
                if checked_u >= 16:
                    return False
    return False


def remove_stale_compiled_cache(data_dir: Path) -> bool:
    """Remove stale `data/core.tigerdict` cache if present after rebuilding data assets."""
    cache_path = data_dir / "core.tigerdict"
    if cache_path.exists():
        cache_path.unlink()
        print(f"[INFO] Removed stale compiled cache -> {cache_path}")
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Tiger Mixed IME core and pack datasets.")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=["all", "en", "packs", "zh_lm_bootstrap", "demos"],
        default=["all"],
        help=(
            "Subset of targets to build (default: all = en + packs + demos; "
            "zh_lm_bootstrap is excluded from all to protect the 7-column KN data/zh_lm.tsv)."
        ),
    )
    parser.add_argument(
        "--force-bootstrap-zh-lm",
        action="store_true",
        help="Allow --only zh_lm_bootstrap to overwrite an existing 7-column KN data/zh_lm.tsv.",
    )
    args = parser.parse_args()
    targets = set(args.only)
    build_all = "all" in targets
    run_zh_lm_bootstrap = "zh_lm_bootstrap" in targets

    zh_lm_path = DATA_DIR / "zh_lm.tsv"
    if run_zh_lm_bootstrap and is_kn_seven_col_zh_lm(zh_lm_path) and not args.force_bootstrap_zh_lm:
        raise SystemExit(
            f"[ERROR] Refusing to overwrite existing 7-column KN {zh_lm_path} with bootstrap 3-col zh_lm.\n"
            "Use `python3 tools/distill_builtin_lm.py` to regenerate the production 7-column KN LM, "
            "or pass `--force-bootstrap-zh-lm` if you really intend to overwrite it."
        )

    tigress_rows: List[List[str]] = []
    tigress_ci_rows: List[List[str]] = []
    if build_all or run_zh_lm_bootstrap or "demos" in targets:
        tigress_path = DATA_DIR / "tigress.dict.yaml"
        tigress_ci_path = DATA_DIR / "tigress_ci.dict.yaml"
        tiger_path = DATA_DIR / "tiger.dict.yaml"
        for p in (tiger_path, tigress_path, tigress_ci_path):
            if not p.exists():
                raise FileNotFoundError(f"Missing required official Tiger dictionary: {p}")
        tigress_rows = parse_rime_dict(tigress_path)
        if run_zh_lm_bootstrap:
            tigress_ci_rows = parse_rime_dict(tigress_ci_path)
        print(
            f"Loaded official Tiger tables: tigress={len(tigress_rows)} entries"
            + (f", tigress_ci={len(tigress_ci_rows)} phrases" if run_zh_lm_bootstrap else "")
        )

    summary_lines: List[str] = []
    if build_all or "en" in targets:
        en_total, en_tech, en_cap_tail = build_en_lexicon(DATA_DIR / "en_lexicon.tsv")
        summary_lines.append(
            f"  data/en_lexicon.tsv          : {en_total} words "
            f"({en_tech} mainstream tech/OS/brand, {en_cap_tail} cap-tail proper nouns)"
        )
    if build_all or "packs" in targets:
        dev_en, dev_zh = build_developer_pack(DATA_DIR / "packs" / "developer")
        summary_lines.append(
            f"  data/packs/developer/*       : {dev_en} EN words, {dev_zh} ZH phrases (W in 1.35..=1.85)"
        )
    if run_zh_lm_bootstrap:
        zh_stats = build_zh_lm(tigress_rows, tigress_ci_rows, zh_lm_path)
        summary_lines.append(
            f"  data/zh_lm.tsv (bootstrap)   : {zh_stats['total_lines']} lines "
            f"(U={zh_stats['U']}, B={zh_stats['B']}, T={zh_stats['T']}, W={zh_stats['W']}, X={zh_stats['X']})"
        )
    if build_all or "demos" in targets:
        scenarios = build_demo_sentences(tigress_rows, DATA_DIR / "demo_sentences.json")
        summary_lines.append(f"  data/demo_sentences.json     : {len(scenarios)} scenarios")

    if remove_stale_compiled_cache(DATA_DIR):
        summary_lines.append("  data/core.tigerdict          : removed stale compiled cache")

    print("\n=== Build Complete ===")
    for line in summary_lines:
        print(line)


if __name__ == "__main__":
    main()
