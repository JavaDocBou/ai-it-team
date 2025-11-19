from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai_tools import SerperDevTool, CodeInterpreterTool  # Example tools; add custom ones for Java/Git

import yaml  # To load your YAML if needed for custom mapping

@CrewBase
class JavaDevelopmentCrew:
    """Crew for multi-agent Java app development"""
    agents_config = 'config/agents.yaml'  # Relative path

    def __init__(self):
        with open(self.agents_config, 'r') as file:
            self.config = yaml.safe_load(file)

    @agent
    def product_owner(self) -> Agent:
        return Agent(config=self.config['product_owner'], verbose=True)

    @agent
    def tech_lead(self) -> Agent:
        return Agent(config=self.config['tech_lead'], tools=[SerperDevTool()], verbose=True)  # Add tools as needed

    # For multiples: Create base and instantiate in crew
    def create_developers(self):
        return [Agent(config=self.config['developer'], verbose=True) for _ in range(3)]  # Or dynamic based on 'instances'

    # Similarly for qa_tester (2 instances), etc.

    # Define tasks (you'll need to add these; they describe what agents do)
    @task
    def gather_requirements(self) -> Task:
        return Task(
            description="Collect client requirements and create backlog.",
            expected_output="Refined user stories and priorities.",
            agent=self.product_owner()
        )

    @task
    def design_architecture(self) -> Task:
        return Task(
            description="Design Java Spring Boot architecture based on requirements.",
            expected_output="High-level design document.",
            agent=self.tech_lead()
        )

    # Add more tasks for development, testing, deployment, security reviews, etc.

    @crew
    def development_crew(self) -> Crew:
        all_agents = [self.product_owner(), self.tech_lead()] + self.create_developers() + [...]  # Add all
        all_tasks = [self.gather_requirements(), self.design_architecture(), ...]  # Sequence tasks
        return Crew(
            agents=all_agents,
            tasks=all_tasks,
            process=Process.hierarchical,  # Or sequential; hierarchical allows TechLead to manage others
            verbose=True  # For debugging
        )
