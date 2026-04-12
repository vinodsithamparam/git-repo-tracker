# 🏥 Local Medical AI Agent 

A hybrid AI system built with **LangChain** and **Ollama** to automate medical data cleaning and patient feedback classification.

## 🚀 Overview
This project uses a **ReAct Agent** for intelligent data imputation and a **Direct LCEL Chain** for high-speed batch classification of patient feedback. It is designed to run 100% locally on Windows to ensure patient data privacy.

## 🛠️ Tech Stack
* **Language:** Python 3.9+
* **Framework:** LangChain (OllamaLLM)
* **LLM:** Gemma 4:e2b (Running via Ollama)
* **Data Processing:** Pandas & NumPy

## 📋 Features
- **Intelligent Imputation:** Uses an AI agent to decide between `median`, or `zero` based on column context.
- **Batch Classification:** Processes patient feedback into "Checkup" or "Requires Treatment" categories using optimized batch chains.
- **Windows Optimized:** Designed to fit within 12GB RAM constraints.

## ⚙️ Setup & Installation
1. **Clone the repository:**
   ```bash
   git clone https://github.com/vinodsithamparam/data-cleaning-agent.git
   cd data-cleaning-agent

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt

3. **Run the gemma4:e2b model from Ollama and run**
   ```bash
   ollama pull gemma4:e2b

4. **Execute the agent**
   ```bash
   python agent.py

## 🖥️ Example Output
<img width="896" height="322" alt="image" src="https://github.com/user-attachments/assets/1a95145d-47e4-4940-b173-27da6f6a1917" />
<img width="896" height="405" alt="image" src="https://github.com/user-attachments/assets/c56eebd2-1f59-4649-b326-2661fa4fc549" />

