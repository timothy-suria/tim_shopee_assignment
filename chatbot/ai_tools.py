"""
Defines "tools" (functions) that the LLM can call to answer 
"""

from __future__ import annotations
import json, os, re
from datetime import date, datetime, timedelta
from typing import List, Optional

from sqlalchemy import and_
from models import Receipt, get_engine, get_session
from vector_store import VectorStore, cosine_similarity

# ── helpers 

def _today() -> date:
    return date.today()


def _parse_date(s: str) -> Optional[date]:
    for fmt in ("%Y-%m-%d", "%d %B", "%d %b", "%B %d", "%b %d"):
        try:
            d = datetime.strptime(s, fmt).date()
            if d.year == 1900:
                d = d.replace(year=_today().year)
            return d
        except Exception:
            continue
    return None


#  TOOL IMPLEMENTATIONS 

def tool_food_bought_on_date(target_date: str) -> str:
    """Return food items bought on a specific date."""
    engine = get_engine()
    session = get_session(engine)
    d = _parse_date(target_date)
    if d is None:
        return json.dumps({"error": f"Cannot parse date: {target_date}"})
    rows = session.query(Receipt).filter(Receipt.purchase_date == d).all()
    results = []
    for r in rows:
        items = json.loads(r.items_json) if r.items_json else []
        results.append({
            "store": r.store_name,
            "date": str(r.purchase_date),
            "items": [i.get("name") for i in items],
            "total": r.total_amount,
        })
    session.close()
    return json.dumps(results, default=str)


def tool_food_yesterday() -> str:
    """Return food items bought yesterday."""
    yesterday = (_today() - timedelta(days=1)).isoformat()
    return tool_food_bought_on_date(yesterday)


def tool_total_expenses_on_date(target_date: str) -> str:
    """Return total food expenses on a given date."""
    engine = get_engine()
    session = get_session(engine)
    d = _parse_date(target_date)
    if d is None:
        return json.dumps({"error": f"Cannot parse date: {target_date}"})
    rows = session.query(Receipt).filter(Receipt.purchase_date == d).all()
    total = sum(r.total_amount or 0 for r in rows)
    session.close()
    return json.dumps({"date": str(d), "total_expenses": total})


def tool_where_bought_item_last_n_days(item_name: str, days: int = 7) -> str:
    """Find stores where a specific food item was purchased in the last N days."""
    engine = get_engine()
    session = get_session(engine)
    since = _today() - timedelta(days=days)
    rows = (
        session.query(Receipt)
        .filter(Receipt.purchase_date >= since)
        .all()
    )
    matches = []
    for r in rows:
        items = json.loads(r.items_json) if r.items_json else []
        for it in items:
            if item_name.lower() in it.get("name", "").lower():
                matches.append({
                    "store": r.store_name,
                    "date": str(r.purchase_date),
                    "item": it.get("name"),
                    "price": it.get("total"),
                })
    session.close()
    return json.dumps(matches, default=str)


def tool_search_receipts_semantic(query: str) -> str:
    """Semantic search over receipt embeddings using custom vector store."""
    try:
        from google import genai
        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY", ""))
        emb_resp = client.models.embed_content(
            model="gemini-embedding-exp-03-07",
            contents=query,
        )
        q_emb = list(emb_resp.embeddings[0].values)
    except Exception as e:
        return json.dumps({"error": f"Embedding failed: {e}"})

    vs = VectorStore(db_path="vectors.db")
    results = vs.search(q_emb, top_k=5)
    out = [{"id": rid, "score": round(sim, 4), "metadata": meta} for rid, sim, meta in results]
    return json.dumps(out, default=str)


# GEMINI TOOL DEFINITIONS

from google import genai
from google.genai import types

_food_bought_on_date_decl = types.FunctionDeclaration(
    name="food_bought_on_date",
    description="Get food items bought on a specific date. Use for questions like 'what did I buy yesterday' or 'what food did I buy on 20 June'.",
    parameters=types.Schema(
        type="OBJECT",
        properties={
            "target_date": types.Schema(type="STRING", description="Date in YYYY-MM-DD format."),
        },
        required=["target_date"],
    ),
)

_total_expenses_on_date_decl = types.FunctionDeclaration(
    name="total_expenses_on_date",
    description="Get total food expenses on a specific date.",
    parameters=types.Schema(
        type="OBJECT",
        properties={
            "target_date": types.Schema(type="STRING", description="Date in YYYY-MM-DD format."),
        },
        required=["target_date"],
    ),
)

_where_bought_item_decl = types.FunctionDeclaration(
    name="where_bought_item_last_n_days",
    description="Find stores where a specific food item was purchased in the last N days.",
    parameters=types.Schema(
        type="OBJECT",
        properties={
            "item_name": types.Schema(type="STRING", description="Food item name to search for."),
            "days": types.Schema(type="INTEGER", description="Number of past days to search. Default 7."),
        },
        required=["item_name"],
    ),
)

_search_semantic_decl = types.FunctionDeclaration(
    name="search_receipts_semantic",
    description="Semantic search over receipt data using vector similarity. Use when other tools cannot answer.",
    parameters=types.Schema(
        type="OBJECT",
        properties={
            "query": types.Schema(type="STRING", description="Free-text search query."),
        },
        required=["query"],
    ),
)

TOOLS = types.Tool(function_declarations=[
    _food_bought_on_date_decl,
    _total_expenses_on_date_decl,
    _where_bought_item_decl,
    _search_semantic_decl,
])

TOOL_DISPATCH = {
    "food_bought_on_date": lambda args: tool_food_bought_on_date(args["target_date"]),
    "total_expenses_on_date": lambda args: tool_total_expenses_on_date(args["target_date"]),
    "where_bought_item_last_n_days": lambda args: tool_where_bought_item_last_n_days(
        args["item_name"], int(args.get("days", 7))
    ),
    "search_receipts_semantic": lambda args: tool_search_receipts_semantic(args["query"]),
}


# ORCHESTRATOR 

def ask(user_question: str) -> str:
    """Full tool-calling loop: send question -> call tools -> return final answer."""
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        return "(GEMINI_API_KEY not set - cannot run AI Q&A)"

    client = genai.Client(api_key=api_key)
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

    system_instruction = (
        "You are a helpful food-expense assistant. "
        "Use the provided tools to look up the user's receipt data before answering. "
        "Today's date is " + _today().isoformat() + "."
    )

    contents = [types.Content(
        role="user",
        parts=[types.Part.from_text(text=user_question)],
    )]

    # up to 5 rounds of tool calls
    for _ in range(5):
        resp = client.models.generate_content(
            model=model_name,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                tools=[TOOLS],
            ),
        )

        # Check for function calls in the response
        part = resp.candidates[0].content.parts[0]

        if part.function_call:
            fn_call = part.function_call
            fn_name = fn_call.name
            fn_args = dict(fn_call.args) if fn_call.args else {}

            # Execute the tool
            result_str = TOOL_DISPATCH.get(fn_name, lambda a: '{"error":"unknown tool"}')(fn_args)

            # Add the model's response and tool result to conversation
            contents.append(resp.candidates[0].content)
            contents.append(types.Content(
                role="user",
                parts=[types.Part.from_function_response(
                    name=fn_name,
                    response=json.loads(result_str),
                )],
            ))
        else:
            # No tool call 
            return resp.text or "(no answer)"

    return resp.text or "(no answer)"
