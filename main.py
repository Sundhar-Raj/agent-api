"""
main.py  —  Interactive single-input mode.

Usage:
  python main.py          → prompts for text, runs agent, prints result
  python evaluate.py      → runs full eval suite
  uvicorn api:app --reload → starts FastAPI server
"""
import os, logging
from pymongo import MongoClient
from dotenv import load_dotenv
from graph import build_graph
from state import AgentState

load_dotenv()
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s")

def main():
    collection = MongoClient(os.getenv("MONGO_URL"))["Mydatabase"]["mails"]
    app        = build_graph(collection)
    raw_input  = input("Enter the data: ").strip()

    final: AgentState = app.invoke({
        "raw_input": raw_input, "plan": None,
        "extracted_data": None, "validated_result": None,
        "errors": [], "retry_count": 0, "status": "planning",
    })

    print("\n" + "=" * 50)
    print(f"Status : {final['status']}")
    if final["status"] == "done":
        print("Result :", final["validated_result"])
    else:
        print("Errors :")
        for e in final["errors"]:
            print(" •", e)
    print("=" * 50)

if __name__ == "__main__":
    main()
