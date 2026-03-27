# pi-tool-search-extension

Semantic tool and skill discovery for pi.

This package adds a `tool_search` tool that indexes active tools, deferred tools, and local skills, then ranks them by semantic and lexical similarity.

## Features

- Semantic search across tools and skills
- Strong-skill hints that tell the agent to read `SKILL.md`
- Deferred-tool loading when a match is found
- English-only query normalization with keyword hints for non-English requests
- Better namespace matching for direct queries like `pdf`

## Install

Install from GitHub with pi:

```bash
pi install git:github.com/trotsky1997/pi-tool-search-extension
```

Or pin a ref:

```bash
pi install git:github.com/trotsky1997/pi-tool-search-extension@v0.1.0
```

## Usage

Ask pi to use `tool_search`, for example:

- `Use tool_search to find PDF handling capabilities`
- `Use tool_search to find browser automation`
- `Use tool_search to find citation tools`

## Development

```bash
npm install
npx tsc --noEmit --skipLibCheck --module nodenext --moduleResolution nodenext --target es2022 index.ts
```

## Package Layout

This repository is itself a pi package. The extension entrypoint is declared in `package.json` under the `pi.extensions` key.
