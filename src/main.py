import os
from dotenv import load_dotenv

load_dotenv()

from src.services.llm.base import LLMBase
from src.services.llm.huggingface import HuggingFace

from src.components.parser.languages.python import PythonParser
from src.components.parser.linker import Linker

def main():
    parser = PythonParser()

    res = []

    res.append(parser.parse("folder1/folder2/person.py", """
                       from folder1.folder2.main3 import Human

class Person:
    def __init__(self, name, age):
        self.name = name
        self.age = age

def add(x, y):
    human = Human()
    print(human.make_human())
    return x + y
    """, "person"))
    
    res.append(parser.parse("folder1/folder2/main3.py", """
                            class Human:
    def make_human():
        return "Human created"
        """, "main3"))
    
    linker = Linker()
    linked = linker.link(res)
    
    print("linked = ", linked)
    
    relations = []
    
    for r in res: 
        relations.extend(r.relations)
    print("ALL = ", relations)

main()

# import os
# from dotenv import load_dotenv
# from neo4j import GraphDatabase

# load_dotenv()  

# NEO4J_URI = os.getenv("NEO4J_URI")
# NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
# NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

# missing = [k for k,v in {
#     "NEO4J_URI": NEO4J_URI,
#     "NEO4J_USERNAME": NEO4J_USERNAME,
#     "NEO4J_PASSWORD": NEO4J_PASSWORD
# }.items() if not v]

# if missing:
#     raise RuntimeError(f"Missing environment variables: {', '.join(missing)}")

# driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))

# def test_connection():
#     with driver.session() as session:
#         value = session.run("RETURN 1 AS ok").single()["ok"]
#         print("Connected, ok =", value)

# if __name__ == "__main__":
#     test_connection()
#     driver.close()