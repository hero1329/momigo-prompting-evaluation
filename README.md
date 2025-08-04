# Prompt Optimizer Crew

Welcome to the **Prompt Optimizer Crew** project, powered by [crewAI](https://crewai.com). This template helps you set up a multi-agent AI system with ease, leveraging the powerful and flexible framework provided by crewAI. Our goal is to enable your agents to collaborate effectively on complex tasks, maximizing their collective intelligence and capabilities.

## Installation

Make sure you have **Python >= 3.10 and < 3.13** installed ([download here](https://www.python.org/downloads/release/python-31011/)).  
This project uses [UV](https://docs.astral.sh/uv/) for dependency management.

### 1. if you haven't already, install `uv`

```bash
python -m venv .venv
pip install uv
```

### 2. Next, navigate to your project directory and install the dependencies

```bash
uv pip install -r pyproject.toml
```

### 3. Create file `.env`

```env
OPENAI_API_KEY=sk-*****
```

### 4. Run project

```bash
uv run kickoff
```
Attempts to optimize the prompt used for RAG by running multiple iterations