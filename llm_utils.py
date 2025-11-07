import pandas as pd
import openai
from dotenv import load_dotenv
import os

load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

CSV_PATH = "data/dataset_ibm.csv"

def load_csv_context():
    """CSV-dən məlumat oxuyur və DataFrame qaytarır."""
    try:
        df = pd.read_csv(CSV_PATH)
        return df
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return pd.DataFrame()

def ask_llm(question: str, df: pd.DataFrame) -> str:
    """Sadə NLP + statistika ilə suallara cavab verir."""
    q = question.lower()
    
    if df.empty:
        return "Dataset not loaded."

    try:
        if "employees left" in q or "attrition" in q:
            if "female" in q:
                left_count = df[(df["Attrition"].str.lower() == "yes") & (df["Gender"].str.lower() == "female")].shape[0]
                stayed_count = df[(df["Attrition"].str.lower() == "no") & (df["Gender"].str.lower() == "female")].shape[0]
                return f"Answer: {left_count} female employees left, {stayed_count} stayed."
            elif "male" in q:
                left_count = df[(df["Attrition"].str.lower() == "yes") & (df["Gender"].str.lower() == "male")].shape[0]
                stayed_count = df[(df["Attrition"].str.lower() == "no") & (df["Gender"].str.lower() == "male")].shape[0]
                return f"Answer: {left_count} male employees left, {stayed_count} stayed."
            else:
                left_count = df[df["Attrition"].str.lower() == "yes"].shape[0]
                stayed_count = df[df["Attrition"].str.lower() == "no"].shape[0]
                return f"Answer: {left_count} employees left, {stayed_count} stayed."

        elif "average age" in q:
            if "female" in q:
                if "left" in q:
                    avg = df[(df["Attrition"].str.lower() == "yes") & (df["Gender"].str.lower() == "female")]["Age"].mean()
                else:
                    avg = df[(df["Attrition"].str.lower() == "no") & (df["Gender"].str.lower() == "female")]["Age"].mean()
            elif "male" in q:
                if "left" in q:
                    avg = df[(df["Attrition"].str.lower() == "yes") & (df["Gender"].str.lower() == "male")]["Age"].mean()
                else:
                    avg = df[(df["Attrition"].str.lower() == "no") & (df["Gender"].str.lower() == "male")]["Age"].mean()
            else:
                if "left" in q:
                    avg = df[df["Attrition"].str.lower() == "yes"]["Age"].mean()
                else:
                    avg = df[df["Attrition"].str.lower() == "no"]["Age"].mean()
            return f"Answer: The average age is {avg:.2f}"

        elif "average monthly income" in q:
            if "female" in q:
                if "left" in q:
                    avg = df[(df["Attrition"].str.lower() == "yes") & (df["Gender"].str.lower() == "female")]["MonthlyIncome"].mean()
                else:
                    avg = df[(df["Attrition"].str.lower() == "no") & (df["Gender"].str.lower() == "female")]["MonthlyIncome"].mean()
            elif "male" in q:
                if "left" in q:
                    avg = df[(df["Attrition"].str.lower() == "yes") & (df["Gender"].str.lower() == "male")]["MonthlyIncome"].mean()
                else:
                    avg = df[(df["Attrition"].str.lower() == "no") & (df["Gender"].str.lower() == "male")]["MonthlyIncome"].mean()
            else:
                if "left" in q:
                    avg = df[df["Attrition"].str.lower() == "yes"]["MonthlyIncome"].mean()
                else:
                    avg = df[df["Attrition"].str.lower() == "no"]["MonthlyIncome"].mean()
            return f"Answer: The average monthly income is {avg:.2f}"

        elif "maximum salary" in q or "highest income" in q:
            val = df["MonthlyIncome"].max()
            return f"Answer: The maximum monthly income is {val:.2f}"
        elif "minimum salary" in q or "lowest income" in q:
            val = df["MonthlyIncome"].min()
            return f"Answer: The minimum monthly income is {val:.2f}"

        else:
            prompt = f"Use the following data to answer concisely:\n{df.to_string(index=False)}\nQuestion: {question}\nAnswer:"
            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.2,
                max_tokens=200
            )
            return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Error calculating answer: {e}"
