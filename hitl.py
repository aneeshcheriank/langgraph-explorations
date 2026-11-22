from typing import Annotated, TypedDict
from operator import add
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command


class State(TypedDict):
    user_input: str
    dynamic_guidance: str | None
    history: Annotated[list[str], add]

def agent_node(state: State):
    guidance = state.get("dynamic_guidance", "")
    prompt = f"Task: {state.get('user_input')}" + (f"Guidance: {guidance}" if guidance else "")
    return {"history": [f"Produce result for -> {prompt}"]}

# node to capture the Human feedback
def steer_node(state: State):
    # interrupt to pause the execution
    reply = interrupt({
        "latest_output": state["history"][-1],
        "prompt": "Enter guidance to continue or 'done' to finish:"
    })
    # if the input is done then stop the flow
    if isinstance(reply, str) and reply.strip().lower() == "done":
        return {"dynamic_guidance": None}
    return {"dynamic_guidance": str(reply)}


def router(state: State):
    if state.get("dynamic_guidance") is None:
        return END
    else:
        return "agent_node"

graph = StateGraph(State)
checkpoint = InMemorySaver()

# nodes
graph.add_node("agent_node", agent_node)
graph.add_node("steer_node", steer_node)

# edges
graph.add_edge(START, "agent_node")
graph.add_edge("agent_node", "steer_node")
graph.add_conditional_edges("steer_node", router,
                            {
                                END: END,
                                "agent_node": "agent_node"
                            })

# need a checkpointer for saving the state during pause
app = graph.compile(checkpointer=checkpoint)
# thread_id to restart the execution
config = {"configurable": {"thread_id": "session_1"}}

# need to assign the app.invoke()
state = app.invoke({
    "user_input": "what is the weather today?",
    "dynamic_guidance": None,
    "history": []
    },
    config=config
)

if __name__ == "__main__":
    # check interrupt in the state
    while "__interrupt__" in state:
        # parse the payload (the dictionary assigned in the interrupt dictionary)
        payload = state["__interrupt__"][0].value
        print("\nLatest ouput:", payload["latest_output"])
        user_reply = input(f"{payload['prompt']}").strip()
        state = app.invoke(Command(resume=user_reply), config=config)