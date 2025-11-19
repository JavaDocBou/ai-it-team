import yaml
import os
from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI

# =================================================================
# LM STUDIO CONFIGURATION
# =================================================================
# The OpenAI SDK crashes if it doesn't find an API key, even for local servers.
# We set a dummy key "lm-studio" to bypass this check.
os.environ["OPENAI_API_KEY"] = "lm-studio"
os.environ["OPENAI_API_BASE"] = "http://localhost:1234/v1"

# Configure the LLM to point to your local machine
# Make sure LM Studio is running and the server is started (Green bar)
lm_studio_llm = ChatOpenAI(
    # The name doesn't matter for local inference
    base_url="http://localhost:1234/v1",
    temperature=0.7
)

def load_config():
    """Loads the agents.yaml file."""
    if not os.path.exists('agents.yaml'):
        raise FileNotFoundError("agents.yaml not found in project root.")

    with open('agents.yaml', 'r') as f:
        return yaml.safe_load(f)

# =================================================================
# FACTORY METHODS
# =================================================================
def create_agent(agent_config):
    """Factory to create an Agent instance from YAML config."""
    print(f"Creating Agent: {agent_config['name']} ({agent_config['role']})")

    return Agent(
        role=agent_config['role'],
        goal=agent_config['goal'],
        backstory=agent_config['backstory'],
        verbose=agent_config.get('verbose', True),
        allow_delegation=True,
        llm=lm_studio_llm  # <--- Injecting the Local LLM here
    )

def create_task(task_config, agents_map):
    """Factory to create a Task instance and assign it to the correct agent."""
    agent_name = task_config['agent']

    # Find the agent object that matches the name in the YAML task definition
    assigned_agent = agents_map.get(agent_name)

    if not assigned_agent:
        print(f"Warning: Task '{task_config['name']}' assigned to unknown agent '{agent_name}'")
        return None

    return Task(
        description=task_config['description'],
        agent=assigned_agent,
        expected_output="Clear deliverables based on the task description."
    )

# =================================================================
# MAIN EXECUTION
# =================================================================
def run_team():
    try:
        config = load_config()
    except FileNotFoundError as e:
        print(e)
        return

    print(f"Starting Project: {config.get('project_name', 'Multi-Agent System')}")

    # 1. Instantiate Agents
    agents_map = {}
    agent_instances = []

    for agent_conf in config['agents']:
        agent = create_agent(agent_conf)
        agents_map[agent_conf['name']] = agent
        agent_instances.append(agent)

    # 2. Instantiate Tasks
    task_instances = []
    for task_conf in config['tasks']:
        task = create_task(task_conf, agents_map)
        if task:
            task_instances.append(task)

    # 3. Orchestrate with CrewAI
    # Sequential process: PO -> Tech Lead -> Devs -> QA
    team_crew = Crew(
        agents=agent_instances,
        tasks=task_instances,
        verbose=True,
        process=Process.sequential
    )

    # 4. Kickoff
    user_requirements = input("\nENTER CLIENT REQUIREMENTS: ")

    # Provide the input to the first agent (Alice_PO)
    result = team_crew.kickoff(inputs={'requirements': user_requirements})

    print("\n\n########################")
    print("## FINAL DELIVERABLE ##")
    print("########################\n")
    print(result)

if __name__ == "__main__":
    run_team()
