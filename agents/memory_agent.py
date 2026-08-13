from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="qwen2.5:3b")


def generate_contextual_answer(question, generated_sql, sql_result, history):
    history_text = ""

    for item in history[-5:]:
        history_text += f"""
Utilisateur : {item["question"]}
SQL : {item["sql"]}
Résultat : {item["result"]}
Réponse : {item["answer"]}
"""

    prompt = f"""
Tu es un assistant Business Intelligence.

Voici l'historique récent de la conversation :

{history_text}

Nouvelle question utilisateur :
{question}

SQL généré :
{generated_sql}

Résultat SQL :
{sql_result}

Réponds en français, clairement, comme un analyste BI.
Si la question est une suite comme "pourquoi ?", utilise l'historique.
"""

    return llm.invoke(prompt)