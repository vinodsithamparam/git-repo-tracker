import pandas as pd
import json
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain.agents import AgentExecutor, create_react_agent, Tool
from langchain_core.output_parsers import StrOutputParser

df = pd.read_csv('patient_vitals_dataset.csv')
llm = OllamaLLM(model="gemma4:e2b", temperature=0)

def check_imputation(column_name: str):
    """ Checks if column requires imputation """
    column_name = column_name.strip()
    if column_name not in df.columns: return f"Error: {column_name} missing."
    nulls = df[column_name].isnull().sum()
    dtype = str(df[column_name].dtype)
    return f"Column '{column_name}' ({dtype}) has {nulls} missing values."

def apply_cleaning(instruction: str):
    """ Cleans the column with the respective method, median/zero """
    try:
        col, method = [x.strip() for x in instruction.split(":")]
        if method == "median": df[col] = df[col].fillna(df[col].median())
        elif method == "zero": df[col] = df[col].fillna(0)
        return f"Successfully applied {method} to {col}."
    except Exception as e: return f"Error: {str(e)}"

# declare tool set
tools = [
    Tool(
        name="DataAnalyzer", 
        func=check_imputation, 
        description="Check if a column needs imputation. Input: column name string."
    ),
    Tool(
        name="DataCleaner", 
        func=apply_cleaning, 
        description="Apply median/zero/mode imputation."
    )
]

def run_batch_classification(dataframe, source_col="Feedback"):
    """ Batch processing using chains """    

    classify_prompt = ChatPromptTemplate.from_template(
        "Classify these patient feedback entries as 'Checkup' or 'Requires Treatment'.\n"
        "Return a JSON list of strings only.\n"
        "Entries: {entries}"
    )
    
    # LCEL Chain: Prompt -> LLM -> String
    chain = classify_prompt | llm | StrOutputParser()
    
    # process by a batch of 20 rows at a time instead of 1 row at a time 
    batch_size = 20
    all_feedbacks = dataframe[source_col].tolist()
    final_categories = []

    for i in range(0, len(all_feedbacks), batch_size):
        batch = all_feedbacks[i:i+batch_size]
        print(f"Processing rows {i} to {i+len(batch)}...")
        
        response = chain.invoke({"entries": batch})
        
        # Parse JSON output
        try:
            # Clean possible markdown formatting from LLM
            clean_json = response.replace('```json', '').replace('```', '').strip()
            batch_results = json.loads(clean_json)
            final_categories.extend(batch_results)
        except:
            print(f"Warning: Batch {i} failed to parse. Using 'Unknown'.")
            final_categories.extend(["Unknown"] * len(batch))
            
    return final_categories[:len(dataframe)]


def main():
    template = """
    Answer the following questions as best you can. You have access to the following tools:

    {tools}

    Use the following format:

    Question: the input question you must answer
    Thought: you should always think about what to do
    Action: the action to take, should be one of [{tool_names}]
    Action Input: the input to the action
    Observation: the result of the action
    ... (this Thought/Action/Action Input/Observation can repeat N times)
    Thought: I now know the final answer
    Final Answer: the final answer to the original input question

    Begin!

    Question: {input}
    Thought:{agent_scratchpad}

    """
    
    prompt = PromptTemplate.from_template(template)
    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)

    print("--- Phase 1: Agentic Cleaning ---")
    agent_query = "Clean 'Heart_Rate' and 'Temperature_C' using the best medical methods."
    agent_executor.invoke({"input": agent_query})

    print("\n--- Phase 2: Chained Classification ---")
    df['Visit_Type'] = run_batch_classification(df)

    df.to_csv("hybrid_agent_output.csv", index=False)
    print("\nProcess Complete")

if __name__ == "__main__":
    main()