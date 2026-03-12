import os
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import BaseTool
from langchain_community.tools import DuckDuckGoSearchRun
from typing import Type
from pydantic import BaseModel, Field

os.environ["OPENAI_API_KEY"] = "sk-fake-no-usar"
os.environ["GROQ_API_KEY"] = "" # AGREGAR API ANTHROPIC

llm = LLM(
    model="groq/llama-3.1-8b-instant",
    temperature=0.2,
)

class DuckDuckGoInput(BaseModel):
    query: str = Field(..., description="Consulta.")

class MyDuckDuckGoTool(BaseTool):
    name: str = "DuckDuckGo Search"
    description: str = "Busca en web."
    
    args_schema: Type[BaseModel] = DuckDuckGoInput
    
    def _run(self, query: str) -> str:
        search = DuckDuckGoSearchRun()
        try:
            return search.invoke(query)[:500]  # límite muy bajo
        except Exception as e:
            return f"Error: {str(e)}"

ddg_tool = MyDuckDuckGoTool()

# 3 agentes
investigador_usa = Agent(
    role="Investigador USA",
    goal="Resumir 3 eventos USA marzo 2026 + impacto Chile. Respuesta muy breve.",
    backstory="Resumes hechos clave.",
    verbose=False,
    allow_delegation=True,
    tools=[ddg_tool],
    llm=llm
)

analista_internacional = Agent(
    role="Analista Internacional",
    goal="Analizar impacto USA en Chile. Respuesta breve.",
    backstory="Predices tendencias corto plazo.",
    verbose=False,
    allow_delegation=False,
    tools=[ddg_tool],
    llm=llm
)

especialista_chileno = Agent(
    role="Especialista Chile",
    goal="Predecir 3 escenarios Chile 2026-2030 con USA. Respuesta breve.",
    backstory="Politólogo chileno.",
    verbose=False,
    allow_delegation=False,
    tools=[ddg_tool],
    llm=llm
)

# Tareas ultra-cortas
tarea1 = Task(
    description="Busca 3 eventos políticos USA marzo 2026 (política Latam, comercio, geopolítica). Incluye impacto Chile. Respuesta muy breve.",
    expected_output="3 bullets.",
    agent=investigador_usa
)

tarea2 = Task(
    description="Toma tarea1 y analiza impacto Chile (relaciones, comercio, seguridad). Predice corto plazo. Breve.",
    expected_output="Análisis 3 puntos.",
    agent=analista_internacional
)

tarea3 = Task(
    description="Integra tarea1 y 2. Predice 3 escenarios Chile 2026-2030 (optimista/neutral/pesimista) con USA. Breve.",
    expected_output="Escenarios + conclusión corta.",
    agent=especialista_chileno
)

crew = Crew(
    agents=[investigador_usa, analista_internacional, especialista_chileno],
    tasks=[tarea1, tarea2, tarea3],
    verbose=False,
    process=Process.sequential,
    memory=False,
    max_iter=4
)

print("Iniciando análisis con 3 agentes (versión muy ligera)...\n")
result = crew.kickoff()

print("\n" + "="*80)
print("RESULTADO FINAL")
print("="*80 + "\n")
print(result)