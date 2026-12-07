#!/bin/bash
# Start llama-server with clef-flash Q4_K_M (~5.8 GB, fits a 16 GB Mac).
# -c 16384: tool-filter requests (query + 8 tool descriptions + instructions)
# can overflow llama.cpp's default 4096 context; give headroom.
# Needs llama.cpp's llama-server on PATH: brew install llama.cpp
set -e
exec llama-server -hf ggml-org/Clef-Flash-GGUF:Q4_K_M --port 8080 -c 16384
