---
title: SHL Assessment Recommender
emoji: 🎯
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
---

# SHL Conversational Assessment Recommender

A conversational agent that recommends SHL Individual Test Solutions based on hiring needs.

## API Endpoints

- `GET /health` → `{"status": "ok"}`
- `POST /chat` → Agent response with recommendations

## Usage

```bash
curl -X POST https://your-space.hf.space/chat \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "I need to hire a Java developer"}]}'
```
