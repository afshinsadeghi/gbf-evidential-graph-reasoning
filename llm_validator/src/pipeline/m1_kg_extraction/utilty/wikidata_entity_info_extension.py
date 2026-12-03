import requests

WIKIDATA_API = "https://www.wikidata.org/w/api.php"
WIKIDATA_SPARQL = "https://query.wikidata.org/sparql"

class WikidataEntityExtention():
    def __init__(self):
        self.logging = False
        # Session with a proper User-Agent
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "WikidataEntityExtension/1.0 (https://github.com/afshin-research/wikidata-extension; contact: see project README)"
        })

    def search_entity(self, label, entity_type="item", language="en"):
        """Find the Q-ID of a label (e.g., 'Donald Trump')"""
        params = {
            "action": "wbsearchentities",
            "format": "json",
            "language": language,
            "search": label,
            "type": entity_type,
            "limit": 1
        }
        response = self.session.get(WIKIDATA_API, params=params)
        response.raise_for_status()
        results = response.json().get("search", [])
        return results[0]["id"] if results else None

    def get_facts_about_entity(self, label, limit=100):
        subject_id = self.search_entity(label)
        if not subject_id:
            print(f"Could not resolve '{label}' to an entity.")
            return

        query = f"""
        SELECT ?propertyLabel ?valueLabel WHERE {{
          wd:{subject_id} ?prop ?value .
          ?property wikibase:directClaim ?prop .
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
        }}
        LIMIT {limit}
        """

        headers = {
            "Accept": "application/sparql-results+json",
            # Same User-Agent here too
            "User-Agent": "WikidataEntityExtension/1.0 (https://github.com/afshin-research/wikidata-extension; contact: see project README)"
        }
        results = False
        #try:
        response = self.session.get(WIKIDATA_SPARQL, params={"query": query}, headers=headers)
        response.raise_for_status()
        results = response.json()["results"]["bindings"]
        #except Exception as e:
        #    print(f"Error querying Wikidata SPARQL endpoint: {e}")
        #    return
        if not results:
            print("No descriptive triples found.")
            return

        triples = set()
        for fact in results:
            prop = fact["propertyLabel"]["value"].replace(" ", "_")
            val = fact["valueLabel"]["value"].replace(" ", "_")
            triple = (label.replace(" ", "_"), prop, val)
            triples.add(triple)
            if self.logging:
                print(f"{label} {prop} {val}.")
        return triples

# Example
if __name__ == "__main__":
    extend_entity = WikidataEntityExtention()
    facts = extend_entity.get_facts_about_entity("Donald Trump", limit=10)
    print(facts)
