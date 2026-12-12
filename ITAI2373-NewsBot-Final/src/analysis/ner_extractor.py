import networkx as nx
from itertools import combinations
import spacy

class EntityRelationshipMapper:
    """Extract entities and map their connections."""

    def __init__(self):
        self.nlp = spacy.load("en_core_web_sm")
        self.graph = nx.Graph()

    def extract_entities(self, article_text):
        doc = self.nlp(article_text)

        return [
            {"entity": ent.text, "type": ent.label_}
            for ent in doc.ents
        ]

    def extract_relationships(self, article_text):
        doc = self.nlp(article_text)
        relationships = []

        for sentence in doc.sents:
            entities = list(dict.fromkeys(
                ent.text for ent in sentence.ents
            ))

            for first, second in combinations(entities, 2):
                relationships.append({
                    "source": first,
                    "target": second,
                    "relationship": "co-occurrence"
                })

        return relationships

    def build_knowledge_graph(self, articles):
        self.graph.clear()

        for article in articles:
            for entity in self.extract_entities(article):
                self.graph.add_node(
                    entity["entity"],
                    entity_type=entity["type"]
                )

            for relation in self.extract_relationships(article):
                source = relation["source"]
                target = relation["target"]

                if self.graph.has_edge(source, target):
                    self.graph[source][target]["weight"] += 1
                else:
                    self.graph.add_edge(
                        source, target,
                        weight=1,
                        relationship="co-occurrence"
                    )

        return self.graph

    def find_entity_connections(self, entity1, entity2):
        try:
            return nx.shortest_path(
                self.graph, entity1, entity2
            )
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []
