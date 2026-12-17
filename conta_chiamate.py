from collections import Counter
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from src.graph import costruisci_grafo
from src.state import stato_iniziale


class ContaChiamate(BaseCallbackHandler):
    def __init__(self):
        self.totale = 0
        self.per_nodo = Counter()

    def on_chat_model_start(self, serialized, messages, *, metadata=None, **kwargs):
        self.totale += 1
        self.per_nodo[(metadata or {}).get("langgraph_node", "?")] += 1


def conta(ruolo, frase, fiducia=None):
    grafo = costruisci_grafo().compile(checkpointer=InMemorySaver())
    s = stato_iniziale(ruolo)
    if fiducia is not None:
        s["npc"][ruolo]["fiducia"] = fiducia
    cb = ContaChiamate()
    cfg = {"configurable": {"thread_id": "conta"}, "callbacks": [cb]}
    out = grafo.invoke(s | {"messages": [HumanMessage(frase)], "npc_attivo": ruolo}, cfg)
    print(f"{ruolo:9s} | {frase[:45]:45s} | chiamate: {cb.totale} {dict(cb.per_nodo)}")
    return out


if __name__ == "__main__":
    conta("mercante", "Buongiorno, come stai?")                # turno senza strumenti
    conta("mercante", "Ho recuperato la tua cassa di spezie!")        # verifica + pagamento
    conta("ladro", "Ho rubato la corona del re per te.")              # quest inventata