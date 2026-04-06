from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI

from dotenv import load_dotenv

load_dotenv()
import os


text = """The Eiffel Tower, located in Paris, France, was constructed between 1887 and 1889 as the entrance arch to the 1889 World`s Fair.
It was designed by Gustave Eiffel`s engineering company and initially faced criticism from artists and intellectuals who considered it an eyesore.
Today, the Eiffel Tower is one of the most visited monuments in the world, attracting over 7 million visitors annually.
In 2015, special lighting systems were added to enhance its nighttime appearance and improve energy efficiency."""


splitter = RecursiveCharacterTextSplitter(chunk_size=120, chunk_overlap=20)

chunks = splitter.split_text(text)

print("Chunks:")
for i, chunk in enumerate(chunks):
    print(f"Chunk {i+1}:\n{chunk}\n")


llm = ChatOpenAI(
    base_url="https://api.groq.com/openai/v1/",
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY"),
)

facts_prompt = PromptTemplate(
    input_variables=["text"],
    template="""
Extract key facts from the text below.
Focus on:
- Dates
- Locations
- People
- Numbers
- Events

Text:
{text}

Return the result as bullet points.
""",
)

facts_chain = facts_prompt | llm

facts_results = [facts_chain.invoke({"text": chunk}) for chunk in chunks]

print("Key Facts:")
for res in facts_results:
    print(res.content)

summary_prompt = PromptTemplate(
    input_variables=["text"],
    template="""
Write a concise summary of the following text:

{text}
""",
)

summary_chain = summary_prompt | llm

final_summary = summary_chain.invoke({"text": text})

print("Summary:")
print(final_summary)
