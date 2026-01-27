# MobiBench

This repository is an implementation of the code for the MobiBench
https://arxiv.org/abs/2512.12634

## Overview

MobiBench is a framework for benchmarking autonomous mobile agents. It runs on a live Android environment and contains a suite of tasks to evaluate agent performance. Key features of MobiBench include:

- **Extensible Agent Framework**: Easily create and integrate your own agents.
- **Flexible Execution Engine**: A modular design that allows for different models, parsers, and agents to be swapped in and out via command-line flags.
- **Standardized Benchmarking**: Provides a consistent way to run tasks and evaluate agent success.

## Setup

### 1. Prerequisites
- Python 3.9+
- Android SDK with ADB (for connection to a real or emulated device)

### 2. Installation
Clone the repository and install the required dependencies.

```bash
git clone https://github.com/your-repo/MobiBench.git # Please replace with the actual repo URL
cd MobiBench
pip install -r requirements.txt
```

### 3. API Key Configuration

This project can use different API providers for the agent's model.

#### Required Environment Variables

You need to set up an API key for the model you intend to use. For example, if you are using a model from OpenRouter or OpenAI, create a `.env` file in the project root directory:

```env
# For OpenRouter API
OPENROUTER_API_KEY=your_openrouter_api_key_here

# For OpenAI API
OPENAI_API_KEY=your_openai_api_key_here
```

The application will load these variables automatically.

## Quick Start

The main entry point for running the benchmark is `run_module.py`. You can configure the agent, model, environment, and other components using command-line flags.

To run the benchmark with a default configuration (the `image_with_explanation` agent and `openai/gpt-4.1` model), execute the following command:

```bash
python run_module.py --agent_name=image_with_explanation --model_name=openai/gpt-4.1
```

### Important Flags:
- `--agent_name`: The agent to use (e.g., `image_with_explanation`, `xml_only`, `divandconq`).
- `--model_name`: The model for the agent to use (e.g., `openai/gpt-4.1`, `anthropic/claude-3-opus`).
- `--parser_name`: The screen parser to use (e.g., `structured_xml`, `UI_element`).
- `--env_name`: The environment to run on (default is `agentbench`).
- `--benchmark_name`: The benchmark to run (default is `agentbench`).
- `--m3a`: A preset flag that uses a specific configuration (`react` prompt, `post` summary, `UI_element` parser).

## Create Your Own Agent

You can easily create and test your own agent within the MobiBench framework.

1.  **Create the Agent File**: Create a new directory and Python file for your agent (e.g., `agent/my_agent/my_agent.py`).

2.  **Implement the Agent Class**: In your new file, define a class that inherits from `agent.base_agent.Agent`. You must implement the `__init__` and `step` methods.

    ```python
    # In agent/my_agent/my_agent.py
    from agent.base_agent import Agent, AgentInteractionResult
    from model.base_model import Model
    from environment.base_env import Env

    class MyAgent(Agent):
        def __init__(self, model: Model, env: Env, **kwargs):
            # Call the super constructor and store necessary components.
            super().__init__(model=model, env=env, name="my_agent")
            # You can accept and store other parameters from kwargs.

        def reset(self, instruction: str):
            # Reset the agent's state for a new task.
            self.instruction = instruction
            # Add any other reset logic here.

        def step(self) -> AgentInteractionResult:
            """
            Performs a single step of the agent's logic.
            """
            # 1. Get the current state from the environment
            current_screen_xml = self.env.get_state()

            # 2. Use the model to decide on an action
            prompt = f"Based on the screen: {current_screen_xml}, what is the next action?"
            action_thought = self.model.query(prompt)
            
            # Parse the model's output into a valid action dictionary
            # (This is a simplified example)
            action = {"action_type": "click", "element_id": "some_button"}

            # 3. Execute the action in the environment
            self.env.step(action)

            # 4. Determine if the task is complete
            done = False # Your logic to check for task completion
            success = True # Your logic to check for success

            # 5. Return the result
            return AgentInteractionResult(
                done=done,
                success=success,
                data={ ... } # Optional data to log
            )
    ```

3.  **Integrate into `run_module.py`**:
    - Import your new agent class at the top of `run_module.py`.
    - Add it to the `_get_agent` function so it can be selected with the `--agent_name` flag.

    ```python
    # In run_module.py

    # ... other imports
    from agent.my_agent.my_agent import MyAgent # 1. Import your agent

    # ...

    def _get_agent(env: Env, model: Model, ...):
        """Gets agent."""
        # ... other agent initializations
        elif _AGENT_NAME.value == "my_agent": # 2. Add your agent here
            agent = MyAgent(model, env)
        else:
            raise ValueError(f"Unknown agent: {_AGENT_NAME.value}")
        return agent
    ```

4.  **Run your agent**:
    ```bash
    python run_module.py --agent_name=my_agent
    ```

## Adding New Tasks

The benchmark loads tasks from the `dataset` directory. To add a new task, you need to follow the expected directory structure.

1.  **Create App and Task Folders**:
    - If it doesn't already exist, create a folder for the application under `dataset/mobibench_dataset_1120/`.
    - Inside the app folder, create a new folder for your task.

    The structure should look like this:
    ```
    dataset/mobibench_dataset_1120/
    └── [AppName]/
        └── [TaskName]/
            ├── instruction.txt
            └── ... (other task-related files)
    ```
    For example: 
    ```
    dataset/mobibench_dataset_1120/
    └── GoogleMaps/
        └── FindCoffeeShop/
            ├── instruction.txt
            └── ground_truth_state.xml
    ```

2.  **Create `instruction.txt`**:
    - Inside your `[TaskName]` folder, create a file named `instruction.txt`.
    - This file should contain a single line of text describing the task's goal (e.g., "Find the nearest coffee shop").

3.  **Provide Necessary Task Files**:
    - The environment (`environment.agentbench.agentbench_env.AgentBenchEnv`) is responsible for loading the task. Ensure any other files required by the environment (such as initial screen captures or ground truth files) are present in the task directory.

The benchmark will automatically discover and run any new tasks that follow this structure.
