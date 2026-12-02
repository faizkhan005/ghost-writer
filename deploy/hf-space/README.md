---
title: Ghost Writer
emoji: 👻
colorFrom: gray
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Reads printed Gregg shorthand (1916) into checked English
---

# Ghost Writer

Upload a photo of a printed Gregg shorthand page (1916 edition) and get English back,
with doubtful words shaded and alternatives one click away.

- Source code: https://github.com/faizkhan005/ghost-writer
- Reader: a fine-tune of `grascii/gregg-vision-v0.2.1` (MIT), runs here on CPU.
- Checker: Qwen3-VL-2B-Instruct (Apache-2.0) on a Modal GPU. It may only choose
  among the candidate words, never write its own. The first check after it has been
  idle takes 1–2 minutes while it wakes up.

This Space is deployed automatically from the GitHub repository; edit the code there.
